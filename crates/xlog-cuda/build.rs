// Build script for xlog-cuda: compiles CUDA kernels to cubin + portable PTX.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Mutex};
use std::time::Instant;

use sha2::{Digest, Sha256};

// Import the canonical kernel list from the shared manifest.
include!("src/kernel_manifest_data.rs");

fn find_nvcc() -> PathBuf {
    // Check NVCC_PATH env var first, then fall back to PATH lookup.
    if let Ok(p) = env::var("NVCC_PATH") {
        let path = PathBuf::from(p);
        if path.exists() {
            return path;
        }
    }
    // Verify nvcc is on PATH.
    match Command::new("nvcc").arg("--version").output() {
        Ok(output) if output.status.success() => PathBuf::from("nvcc"),
        _ => {
            panic!(
                "nvcc not found — required to generate portable PTX/cubin build \
                 artifacts. Install the CUDA toolkit and ensure nvcc is on PATH."
            );
        }
    }
}

fn find_ptxas_override() -> Option<PathBuf> {
    let value = match env::var("XLOG_PTXAS_PATH") {
        Ok(value) if !value.trim().is_empty() => value,
        _ => return None,
    };
    let path = PathBuf::from(value);
    if path.exists() {
        return Some(path);
    }
    panic!(
        "XLOG_PTXAS_PATH points to missing ptxas: {}",
        path.display()
    );
}

fn find_kernel_sources(manifest_dir: &Path) -> PathBuf {
    let packaged_dir = manifest_dir.join("kernels");
    if packaged_dir.is_dir() {
        return packaged_dir;
    }

    let workspace_dir = manifest_dir
        .parent()
        .expect("crate directory must have a parent (workspace crates/)")
        .parent()
        .expect("workspace crates/ directory must have a parent (workspace root)")
        .join("kernels");
    if workspace_dir.is_dir() {
        return workspace_dir;
    }

    panic!(
        "CUDA kernel sources not found. Expected either {} or {}",
        packaged_dir.display(),
        workspace_dir.display()
    );
}

fn write_if_changed(path: impl AsRef<Path>, bytes: impl AsRef<[u8]>) -> std::io::Result<()> {
    let path = path.as_ref();
    let bytes = bytes.as_ref();
    if fs::read(path).ok().as_deref() != Some(bytes) {
        fs::write(path, bytes)?;
    }
    Ok(())
}

fn active_kernel_modules(skip_semantic_kernels: bool) -> Vec<&'static str> {
    KERNEL_CU_NAMES
        .iter()
        .copied()
        .filter(|name| !(skip_semantic_kernels && is_semantic_module(name)))
        .collect()
}

/// Parse the `(major, minor)` CUDA toolkit version from `nvcc --version` output
/// (e.g. `Cuda compilation tools, release 12.8, V12.8.61`).
fn parse_nvcc_release_version(stdout: &str) -> Option<(u32, u32)> {
    let (_, after_release) = stdout.split_once("release ")?;
    let version_token = after_release
        .split(|c: char| c == ',' || c.is_whitespace())
        .next()?;
    let (major, minor) = version_token.split_once('.')?;
    Some((major.parse().ok()?, minor.parse().ok()?))
}

/// Choose default native cubin targets based on the detected NVCC release:
/// Ampere (`sm_80`), Ada (`sm_89`), Hopper (`sm_90`), plus Blackwell
/// datacenter (`sm_100`) and consumer (`sm_120`) when the toolkit supports CUDA 12.8+.
fn default_cubin_archs_for_version(version: Option<(u32, u32)>) -> Vec<String> {
    let mut archs = vec![
        "sm_80".to_string(),
        "sm_89".to_string(),
        "sm_90".to_string(),
    ];
    if matches!(version, Some((major, minor)) if major > 12 || (major == 12 && minor >= 8)) {
        archs.push("sm_100".to_string());
        archs.push("sm_120".to_string());
    }
    archs
}

fn selected_cubin_archs(
    no_cubin: bool,
    requested: Option<&str>,
    nvcc_version: Option<(u32, u32)>,
) -> Vec<String> {
    if no_cubin {
        return Vec::new();
    }
    let Some(requested) = requested else {
        return default_cubin_archs_for_version(nvcc_version);
    };
    let mut seen = BTreeSet::new();
    requested
        .split(',')
        .map(str::trim)
        .filter(|arch| !arch.is_empty() && seen.insert(*arch))
        .map(str::to_owned)
        .collect()
}

fn detect_nvcc_release_version(nvcc: &Path) -> Option<(u32, u32)> {
    Command::new(nvcc)
        .arg("--version")
        .output()
        .ok()
        .filter(|out| out.status.success())
        .and_then(|out| parse_nvcc_release_version(&String::from_utf8_lossy(&out.stdout)))
}

/// `--frandom-seed` was added in CUDA 13.0 NVCC; older CUDA 12.x toolkits reject
/// it with `Unknown option`.
fn nvcc_supports_frandom_seed(version: Option<(u32, u32)>) -> bool {
    matches!(version, Some((major, _)) if major >= 13)
}

fn write_embedded_kernel_data(
    out_dir: &Path,
    active_modules: &[&str],
    cubin_archs: &[String],
    semantic_kernels_built: bool,
    mut artifact_hashes: Vec<(String, u64)>,
) {
    let mut source = String::new();
    source.push_str("// @generated by crates/xlog-cuda/build.rs\n");
    source.push_str("// Portable PTX fallback for sidecar-free Cargo installs.\n\n");
    let arch_spec = match (active_modules, cubin_archs) {
        ([], _) => None,
        (_, []) => Some("ptx-only".to_owned()),
        _ => Some(cubin_archs.join(",")),
    };
    source.push_str(&format!(
        "/// Compiled cubin targets, `ptx-only`, or `None` if kernel compilation was skipped.\n\
         pub const BUILT_CUDA_ARCH_SPEC: Option<&str> = {arch_spec:?};\n\n"
    ));
    source.push_str(&format!(
        "pub(crate) const SEMANTIC_KERNELS_BUILT: bool = {semantic_kernels_built};\n\n"
    ));
    source.push_str("pub(crate) struct EmbeddedKernelPtx {\n");
    source.push_str("    pub(crate) name: &'static str,\n");
    source.push_str("    pub(crate) ptx: &'static str,\n");
    source.push_str("}\n\n");
    source.push_str("pub(crate) const EMBEDDED_PORTABLE_PTX: &[EmbeddedKernelPtx] = &[\n");

    for name in active_modules {
        let ptx_path = out_dir.join(format!("{name}.portable.ptx"));
        source.push_str(&format!(
            "    EmbeddedKernelPtx {{ name: {:?}, ptx: include_str!({:?}) }},\n",
            name,
            ptx_path.display().to_string()
        ));
    }

    source.push_str("];\n\n");
    source.push_str("pub(crate) fn portable_ptx(name: &str) -> Option<&'static str> {\n");
    source.push_str("    EMBEDDED_PORTABLE_PTX\n");
    source.push_str("        .iter()\n");
    source.push_str("        .find(|artifact| artifact.name == name)\n");
    source.push_str("        .map(|artifact| artifact.ptx)\n");
    source.push_str("}\n");

    // Canonical artifact integrity hashes. Hash every kernel artifact this
    // build produced (per-arch cubins + portable PTX). At load time the runtime
    // re-hashes any staged cubin/PTX file and skips it when it diverges from the
    // hash this binary was built against — so a stale staged artifact (e.g. a
    // kernel signature changed but the staged copy was never refreshed) can
    // never launch a mismatched kernel into an illegal address; the loader
    // falls through to the always-fresh embedded portable PTX instead.
    artifact_hashes.sort();
    source.push_str("\npub(crate) const CANONICAL_ARTIFACT_HASHES: &[(&str, u64)] = &[\n");
    for (file_name, hash) in &artifact_hashes {
        source.push_str(&format!("    ({file_name:?}, {hash}u64),\n"));
    }
    source.push_str("];\n\n");
    source.push_str("/// Integrity hash of a kernel artifact (by file name) as produced by this\n");
    source.push_str("/// build, or `None` for a file name this build did not generate.\n");
    source.push_str("pub(crate) fn canonical_artifact_hash(file_name: &str) -> Option<u64> {\n");
    source.push_str("    CANONICAL_ARTIFACT_HASHES\n");
    source.push_str("        .iter()\n");
    source.push_str("        .find(|(name, _)| *name == file_name)\n");
    source.push_str("        .map(|(_, hash)| *hash)\n");
    source.push_str("}\n");

    write_if_changed(out_dir.join("embedded_kernel_data.rs"), source)
        .expect("write embedded kernel metadata");
}

/// FNV-1a 64-bit hash (dependency-free) used to fingerprint kernel artifacts so
/// the loader can detect a staged artifact that diverges from this build.
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in bytes {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn push_wcoj_register_cap(args: &mut Vec<String>, name: &str) {
    if name == "wcoj" {
        args.push("--maxrregcount=64".to_string());
    }
}

fn push_common_nvcc_options(args: &mut Vec<String>, name: &str, nvcc_version: Option<(u32, u32)>) {
    // CUDA 13's CCCL/libcu++ headers require C++17. Apply the dialect to every
    // kernel instead of coupling it to an optional kernel-specific feature.
    args.push("--std=c++17".to_string());

    // NVCC 13+ supports `--frandom-seed` to keep internal PTX symbol suffixes
    // deterministic across build directories and invocation order. CUDA 12.x
    // rejects this option, so gate it on the detected NVCC major version.
    if nvcc_supports_frandom_seed(nvcc_version) {
        args.push(format!("--frandom-seed=xlog-{name}"));
    }
}

fn prepare_semantic_policy_header(out_dir: &Path) -> bool {
    println!("cargo:rerun-if-env-changed=XLOG_SEMANTIC_POLICY_HEADER");
    println!("cargo:rerun-if-env-changed=XLOG_SEMANTIC_POLICY_SHA256");
    println!("cargo:rerun-if-env-changed=XLOG_SEMANTIC_POLICY_NAMESPACE");
    if env::var_os("CARGO_FEATURE_SEMANTIC_POLICY").is_none() {
        write_semantic_policy_identity(out_dir, None);
        return false;
    }
    let path = PathBuf::from(env::var_os("XLOG_SEMANTIC_POLICY_HEADER").expect(
        "semantic-policy requires XLOG_SEMANTIC_POLICY_HEADER pointing to the pinned delivered header",
    ));
    let pin = env::var("XLOG_SEMANTIC_POLICY_SHA256")
        .expect("semantic-policy requires XLOG_SEMANTIC_POLICY_SHA256 from the policy producer");
    assert!(
        pin.len() == 64 && pin.bytes().all(|byte| byte.is_ascii_hexdigit()),
        "XLOG_SEMANTIC_POLICY_SHA256 must contain exactly 64 hexadecimal digits"
    );
    let mut expected = [0; 32];
    for (index, byte) in expected.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&pin[index * 2..index * 2 + 2], 16).unwrap();
    }
    let namespace = env::var("XLOG_SEMANTIC_POLICY_NAMESPACE")
        .expect("semantic-policy requires XLOG_SEMANTIC_POLICY_NAMESPACE from the policy producer");
    assert!(
        namespace.split("::").all(|part| {
            let mut bytes = part.bytes();
            bytes
                .next()
                .is_some_and(|byte| byte.is_ascii_alphabetic() || byte == b'_')
                && bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
        }),
        "XLOG_SEMANTIC_POLICY_NAMESPACE must be a qualified C++ namespace"
    );
    println!("cargo:rerun-if-changed={}", path.display());
    let bytes = fs::read(&path).expect("read delivered semantic policy header");
    // This is the numerical ABI and floating-point policy used by the model
    // owner, not a second implementation of its formulas. Compile the exact
    // verified bytes copied into OUT_DIR, never a subsequently reopened input.
    assert_eq!(
        catalogue_sha256(&bytes),
        expected,
        "semantic policy header digest mismatch"
    );
    write_if_changed(out_dir.join("semantic_policy_numeric.h"), bytes)
        .expect("stage verified semantic policy header");
    write_if_changed(
        out_dir.join("semantic_policy_selection.cuh"),
        format!(
            "#pragma once\n#include \"semantic_policy_numeric.h\"\nnamespace model_policy = ::{namespace};\n"
        ),
    )
    .expect("stage supplied semantic policy namespace");
    write_semantic_policy_identity(out_dir, Some((expected, &namespace)));
    true
}

fn write_semantic_policy_identity(out_dir: &Path, supplied: Option<([u8; 32], &str)>) {
    let mut encoding = b"xlog.semantic-policy.build-identity.v1\0".to_vec();
    match supplied {
        Some((digest, namespace)) => {
            encoding.push(1);
            encoding.extend_from_slice(&digest);
            encoding.extend_from_slice(&(namespace.len() as u64).to_le_bytes());
            encoding.extend_from_slice(namespace.as_bytes());
        }
        None => encoding.push(0),
    }
    write_if_changed(
        out_dir.join("semantic_policy_identity.rs"),
        format!("{:?}\n", catalogue_sha256(&encoding)),
    )
    .expect("stage semantic policy build identity");
}

fn push_semantic_policy_options(args: &mut Vec<String>, name: &str, enabled: bool) {
    if is_semantic_transition_module(name) {
        if enabled {
            args.push("-DXLOG_SEMANTIC_POLICY=1".into());
        }
        args.extend(
            [
                "--fmad=false",
                "--ftz=false",
                "--prec-div=true",
                "--prec-sqrt=true",
            ]
            .into_iter()
            .map(str::to_owned),
        );
    }
}

fn write_semantic_transition_catalogue(out_dir: &Path) {
    println!("cargo:rerun-if-changed=src/semantic_action_catalogue_v1.def");
    let path = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap())
        .join("src/semantic_action_catalogue_v1.def");
    let source = fs::read_to_string(path).expect("read semantic catalogue");
    let lines: Vec<String> = source
        .lines()
        .filter_map(|line| {
            let line = line
                .split('#')
                .next()
                .unwrap()
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            (!line.is_empty()).then_some(line)
        })
        .collect();
    let encoding = lines.join("\n") + "\n";
    let digest = catalogue_sha256(encoding.as_bytes());
    let mut constants = std::collections::BTreeMap::new();
    let mut fields = Vec::new();
    let mut roster = Vec::new();
    let mut declarations = Vec::new();
    let mut generation = None;
    let number = |s: &str| -> u64 {
        match s.strip_prefix("0x") {
            Some(hex) => u64::from_str_radix(hex, 16).expect("hex catalogue integer"),
            None => s.parse().expect("decimal catalogue integer"),
        }
    };
    for line in &lines {
        let parts: Vec<_> = line.split(' ').collect();
        match parts.as_slice() {
            ["generation", n] => {
                assert!(generation.replace(number(n)).is_none());
            }
            ["constant", name, value] => {
                assert!(constants.insert(*name, number(value)).is_none());
            }
            ["field", ordinal, name, role, cardinality] => {
                assert_eq!(number(ordinal) as usize, fields.len());
                fields.push((*name, *role, number(cardinality)));
            }
            ["roster", start, count, lane, kind, slot] => {
                roster.push((
                    number(start),
                    number(count),
                    number(lane),
                    *kind,
                    number(slot),
                ));
            }
            ["domain", name] => {
                assert_eq!(*name, "xlog.semantic-action-catalogue.v3");
            }
            [kind @ ("action" | "opcode"), value, name, signature @ ..] => {
                assert!(!signature.is_empty());
                assert!(declarations
                    .iter()
                    .all(|(k, v, n, _)| *k != *kind || (*v != number(value) && *n != *name)));
                declarations.push((*kind, number(value), *name, signature.join(" ")));
            }
            ["rule", name, meaning @ ..] => {
                assert!(!meaning.is_empty(), "empty catalogue rule {name}");
            }
            _ => panic!("invalid semantic catalogue declaration: {line}"),
        }
    }
    let generation = generation.expect("catalogue generation");
    assert_eq!(fields.len() as u64, constants["FIELD_COUNT"]);
    assert_eq!(fields[1].2, constants["SEMANTIC_OPCODE_CARDINALITY"]);
    let mut rust = format!("const CATALOGUE_ENCODING: &[u8] = {encoding:?}.as_bytes();\nconst CATALOGUE_DIGEST: [u8;32] = {digest:?};\nconst CATALOGUE_GENERATION: u64 = {generation};\n");
    let mut cuda = format!("#pragma once\n#include <stdint.h>\nstatic constexpr uint64_t CATALOGUE_GENERATION = {generation};\n__device__ __constant__ uint8_t CATALOGUE_DIGEST[32] = {{ {} }};\n",
        digest.iter().map(u8::to_string).collect::<Vec<_>>().join(","));
    // Both consumers receive the same values, field signatures, and row layout.
    for name in [
        "TEXT_CARDINALITY",
        "TEXT_NULL",
        "MASK_TOKEN",
        "SCRATCH_BYTES",
        "COMPONENT_COUNT",
        "COMPONENT_KIND_TEXT",
        "COMPONENT_KIND_EDIT",
        "SEMANTIC_OPCODE_CARDINALITY",
        "ACTION_BATCH_ABI",
        "NULL_CATEGORY",
        "NO_EDIT_ACTIVE_MASK",
        "NO_EDIT_NULL_MASK",
        "INSERT_SUPPORT_ACTIVE_MASK",
        "INSERT_SUPPORT_NULL_MASK",
        "INSERT_RULE_ACTIVE_MASK",
        "INSERT_RULE_NULL_MASK",
        "REPLACE_BRANCH_ACTIVE_MASK",
        "REPLACE_BRANCH_NULL_MASK",
        "REPLACE_LEAF_ACTIVE_MASK",
        "REPLACE_LEAF_NULL_MASK",
        "REPLACE_ROOT_ACTIVE_MASK",
        "REPLACE_ROOT_NULL_MASK",
        "REPLACE_WEIGHT_ACTIVE_MASK",
        "REPLACE_WEIGHT_NULL_MASK",
        "SEMANTIC_CATEGORY_CAPACITY",
    ] {
        if name != "NULL_CATEGORY" {
            rust.push_str(&format!("const {name}: usize = {};\n", constants[name]));
        }
        cuda.push_str(&format!(
            "static constexpr uint32_t {name} = {};\n",
            constants[name]
        ));
    }
    rust.push_str("const CATALOGUE_FIELDS: &[SemanticCatalogueField] = &[\n");
    cuda.push_str("struct CatalogueField { uint32_t ordinal, cardinality; const char *name, *role; };\n__device__ const CatalogueField CATALOGUE_FIELDS[] = {\n");
    for (index, (name, role, cardinality)) in fields.iter().enumerate() {
        assert!(*cardinality > 0 && *cardinality <= 65536);
        rust.push_str(&format!("SemanticCatalogueField {{ ordinal:{index}, cardinality:{cardinality}, name:{name:?}, role:{role:?} }},\n"));
        cuda.push_str(&format!(
            "{{{index}, {cardinality}, {name:?}, {role:?}}},\n"
        ));
    }
    rust.push_str("];\n");
    cuda.push_str("};\n");
    rust.push_str("const CATALOGUE_SIGNATURES: &[SemanticCatalogueSignature] = &[\n");
    cuda.push_str("struct CatalogueSignature { uint32_t value; const char *kind, *name, *signature; };\n__device__ const CatalogueSignature CATALOGUE_SIGNATURES[] = {\n");
    for (kind, value, name, signature) in &declarations {
        assert!(*value < 65536);
        for token in signature.split(' ').filter(|s| s.ends_with("_MASK")) {
            assert!(constants.contains_key(token), "undefined mask {token}");
        }
        rust.push_str(&format!("SemanticCatalogueSignature {{ value:{value}, kind:{kind:?}, name:{name:?}, signature:{signature:?} }},\n"));
        cuda.push_str(&format!(
            "{{{value}, {kind:?}, {name:?}, {signature:?}}},\n"
        ));
    }
    rust.push_str("];\n");
    cuda.push_str("};\n");
    rust.push_str("fn semantic_opcode_masks(value: u32) -> Option<(u32,u32)> { match value {\n");
    cuda.push_str("__device__ uint32_t semantic_opcode_active(uint32_t value) { switch(value) {\n");
    for (kind, value, _, signature) in &declarations {
        if *kind != "opcode" || *value == 0 {
            continue;
        }
        let masks: Vec<_> = signature.split(' ').collect();
        assert_eq!(masks.len(), 2);
        rust.push_str(&format!(
            "{value} => Some(({},{})),\n",
            constants[masks[0]], constants[masks[1]]
        ));
        cuda.push_str(&format!("case {value}: return {};\n", constants[masks[0]]));
    }
    rust.push_str("_ => None, } }\n");
    cuda.push_str("default: return 0; } }\n");
    cuda.push_str("__device__ uint32_t semantic_opcode_null(uint32_t value) { switch(value) {\n");
    for (kind, value, _, signature) in &declarations {
        if *kind != "opcode" || *value == 0 {
            continue;
        }
        let masks: Vec<_> = signature.split(' ').collect();
        cuda.push_str(&format!("case {value}: return {};\n", constants[masks[1]]));
    }
    cuda.push_str("default: return 0; } }\n");
    for (kind, name) in [("action", "NO_EDIT"), ("action", "APPLY")] {
        let value = declarations
            .iter()
            .find(|(k, _, n, _)| *k == kind && *n == name)
            .expect("required action declaration")
            .1;
        cuda.push_str(&format!(
            "static constexpr uint32_t ACTION_{name} = {value};\n"
        ));
    }
    let action_field = fields
        .iter()
        .position(|(name, _, _)| *name == "action_class")
        .expect("action class field");
    cuda.push_str(&format!(
        "static constexpr uint32_t ACTION_CLASS_FIELD = {action_field};\n"
    ));
    rust.push_str("const COMPONENTS: &[SemanticComponent] = &[\n");
    cuda.push_str("struct Component { uint64_t offset; uint32_t ordinal, lane, slot, field, kind, cardinality; };\n__device__ __constant__ Component COMPONENTS[] = {\n");
    let mut ordinal = 0;
    let mut offset = 0;
    for (start, count, lane, kind, slot) in roster {
        assert_eq!(start, ordinal, "noncontiguous catalogue roster");
        for field in 0..count {
            let (kind, cardinality) = match kind {
                "text" => (
                    constants["COMPONENT_KIND_TEXT"],
                    constants["TEXT_CARDINALITY"],
                ),
                "edit" => (constants["COMPONENT_KIND_EDIT"], fields[field as usize].2),
                _ => panic!("unknown component kind"),
            };
            rust.push_str(&format!("SemanticComponent {{ offset:{offset}, ordinal:{ordinal}, lane:{lane}, slot:{slot}, field:{field}, kind:{kind}, cardinality:{cardinality} }},\n"));
            cuda.push_str(&format!(
                "{{{offset}, {ordinal}, {lane}, {slot}, {field}, {kind}, {cardinality}}},\n"
            ));
            ordinal += 1;
            offset += cardinality;
        }
    }
    assert_eq!(ordinal, constants["COMPONENT_COUNT"]);
    rust.push_str("];\n");
    cuda.push_str("};\n");
    // Canonical rule bytes remain available to both bindings, including descriptor
    // roles and dependent arity rules used by the admitted device codebooks.
    cuda.push_str(&format!(
        "__device__ __constant__ char CATALOGUE_ENCODING[] = {encoding:?};\n"
    ));
    write_if_changed(out_dir.join("semantic_transition_catalogue.rs"), rust)
        .expect("write Rust catalogue");
    write_if_changed(out_dir.join("semantic_transition_catalogue.cuh"), cuda)
        .expect("write CUDA catalogue");
}

fn catalogue_sha256(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn hash_field(hash: &mut Sha256, bytes: &[u8]) {
    hash.update((bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}

const KERNEL_SOURCE_DATE_EPOCH: &str = "0";

fn cuda_command(program: &Path) -> Command {
    let mut command = Command::new(program);
    // Kernel code has a reproducible compiler clock independent of the wheel's
    // release timestamp, so a new source revision does not invalidate every
    // unchanged CUDA object. The wheel retains its caller-supplied epoch.
    command.env("SOURCE_DATE_EPOCH", KERNEL_SOURCE_DATE_EPOCH);
    command
}

fn resolve_compiler(program: &Path) -> PathBuf {
    if program.components().count() > 1 || program.is_absolute() {
        return program.canonicalize().expect("resolve CUDA compiler");
    }
    for directory in env::split_paths(&env::var_os("PATH").unwrap_or_default()) {
        let candidate = directory.join(program);
        for candidate in [candidate.clone(), candidate.with_extension("exe")] {
            if candidate.is_file() {
                return candidate.canonicalize().expect("resolve compiler on PATH");
            }
        }
    }
    panic!("compiler not found: {}", program.display());
}

fn dependency_paths(output: &[u8]) -> Vec<PathBuf> {
    let text = std::str::from_utf8(output)
        .expect("NVCC dependency paths must be UTF-8")
        .replace("\\\r\n", "")
        .replace("\\\n", "");
    let (_, prerequisites) = text
        .split_once(':')
        .expect("NVCC must emit a Make dependency rule");
    let mut paths = BTreeSet::new();
    let mut path = String::new();
    let mut chars = prerequisites.chars().peekable();
    while let Some(character) = chars.next() {
        match character {
            '\\' => path.push(chars.next().expect("unfinished NVCC path escape")),
            '$' if chars.peek() == Some(&'$') => {
                chars.next();
                path.push('$');
            }
            c if c.is_whitespace() => {
                if !path.is_empty() {
                    paths.insert(PathBuf::from(std::mem::take(&mut path)));
                }
            }
            c => path.push(c),
        }
    }
    if !path.is_empty() {
        paths.insert(PathBuf::from(path));
    }
    assert!(!paths.is_empty(), "NVCC emitted no source dependencies");
    paths.into_iter().collect()
}

struct KernelCompiler {
    nvcc: PathBuf,
    nvcc_version: Option<(u32, u32)>,
    ptxas: Option<PathBuf>,
    out_dir: PathBuf,
    kernels_dir: PathBuf,
    cubin_archs: Vec<String>,
    semantic_policy: bool,
    compiler_key: [u8; 32],
    inputs: Mutex<BTreeMap<PathBuf, [u8; 32]>>,
    reused: AtomicUsize,
    compiled: AtomicUsize,
}

impl KernelCompiler {
    fn input_digest(&self, path: &Path) -> [u8; 32] {
        let path = path
            .canonicalize()
            .unwrap_or_else(|error| panic!("resolve build input {}: {error}", path.display()));
        let mut inputs = self.inputs.lock().expect("kernel input cache poisoned");
        *inputs.entry(path.clone()).or_insert_with(|| {
            let bytes = fs::read(&path)
                .unwrap_or_else(|error| panic!("read build input {}: {error}", path.display()));
            catalogue_sha256(&bytes)
        })
    }

    fn compiler_identity(&self) -> [u8; 32] {
        let mut hash = Sha256::new();
        hash_field(&mut hash, KERNEL_SOURCE_DATE_EPOCH.as_bytes());
        // Only the compiler's input closure is fingerprinted, never an artifact
        // archive, environment tree, source revision or downstream package.
        for compiler in std::iter::once(&self.nvcc).chain(self.ptxas.iter()) {
            hash_field(&mut hash, compiler.as_os_str().as_encoded_bytes());
            hash.update(self.input_digest(compiler));
            let version = cuda_command(compiler)
                .arg("--version")
                .output()
                .expect("read CUDA compiler version");
            assert!(version.status.success(), "CUDA compiler --version failed");
            hash_field(&mut hash, &version.stdout);
            hash_field(&mut hash, &version.stderr);
        }
        let toolkit = self.nvcc.parent().and_then(Path::parent).unwrap();
        for relative in [
            "bin/ptxas",
            "bin/cudafe++",
            "bin/fatbinary",
            "bin/nvlink",
            "nvvm/bin/cicc",
            "version.json",
        ] {
            let path = toolkit.join(relative);
            if path.is_file() {
                hash.update(self.input_digest(&path));
            }
        }
        let libdevice = toolkit.join("nvvm/libdevice");
        if libdevice.is_dir() {
            let mut paths = fs::read_dir(libdevice)
                .expect("read CUDA device library directory")
                .map(|entry| entry.expect("read CUDA device library entry").path())
                .filter(|path| path.extension().is_some_and(|extension| extension == "bc"))
                .collect::<Vec<_>>();
            paths.sort();
            for path in paths {
                hash.update(self.input_digest(&path));
            }
        }
        let host = env::var_os("NVCC_CCBIN").unwrap_or_else(|| {
            if cfg!(windows) {
                "cl".into()
            } else {
                "g++".into()
            }
        });
        hash.update(self.input_digest(&resolve_compiler(Path::new(&host))));
        for name in [
            "PATH",
            "NVCC_CCBIN",
            "NVCC_PREPEND_FLAGS",
            "NVCC_APPEND_FLAGS",
            "CPATH",
            "C_INCLUDE_PATH",
            "CPLUS_INCLUDE_PATH",
        ] {
            println!("cargo:rerun-if-env-changed={name}");
            hash_field(
                &mut hash,
                env::var_os(name).unwrap_or_default().as_encoded_bytes(),
            );
        }
        hash.finalize().into()
    }

    fn nvcc_args(&self, name: &str, arch: &str) -> Vec<String> {
        let mut args = vec![
            format!("-I{}", self.out_dir.display()),
            format!("-arch={arch}"),
            "-O3".to_owned(),
        ];
        push_common_nvcc_options(&mut args, name, self.nvcc_version);
        push_semantic_policy_options(&mut args, name, self.semantic_policy);
        push_wcoj_register_cap(&mut args, name);
        args.push(
            self.kernels_dir
                .join(format!("{name}.cu"))
                .display()
                .to_string(),
        );
        args
    }

    fn compile_artifact(
        &self,
        program: &Path,
        phase: Option<&str>,
        args: &[String],
        file_name: String,
        portable: bool,
    ) -> (String, u64) {
        let dependencies = if phase.is_some() {
            let output = cuda_command(program)
                .args(args)
                .args(["-M", "-MT", "kernel"])
                .output()
                .expect("read NVCC include dependencies");
            assert!(
                output.status.success(),
                "NVCC dependency generation for {file_name} failed:\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            dependency_paths(&output.stdout)
        } else {
            // The assembler consumes the already compiled, possibly downgraded
            // portable PTX; its bytes carry all original include dependencies.
            vec![self.out_dir.join(args.last().expect("PTX assembler input"))]
        };
        let mut hash = Sha256::new();
        hash.update(self.compiler_key);
        hash_field(&mut hash, phase.unwrap_or("ptxas").as_bytes());
        for argument in args {
            hash_field(&mut hash, argument.as_bytes());
        }
        if portable {
            hash_field(
                &mut hash,
                env::var_os("XLOG_PTX_MAX_VERSION")
                    .unwrap_or_default()
                    .as_encoded_bytes(),
            );
        }
        for path in dependencies {
            hash_field(&mut hash, path.as_os_str().as_encoded_bytes());
            hash.update(self.input_digest(&path));
        }
        let input_key: [u8; 32] = hash.finalize().into();
        let output = self.out_dir.join(&file_name);
        let fingerprint = self.out_dir.join(format!("{file_name}.fingerprint"));
        if let Ok(previous) = fs::read(&fingerprint) {
            if previous.len() == 40 && previous[..32] == input_key {
                if let Ok(bytes) = fs::read(&output) {
                    let artifact_hash = fnv1a_64(&bytes);
                    if !bytes.is_empty() && previous[32..] == artifact_hash.to_le_bytes() {
                        self.reused.fetch_add(1, Ordering::Relaxed);
                        return (file_name, artifact_hash);
                    }
                }
            }
        }

        // A failed or interrupted compiler must never leave a reusable entry.
        if fingerprint.exists() {
            fs::remove_file(&fingerprint).expect("invalidate kernel cache entry");
        }
        let temporary = self.out_dir.join(format!("{file_name}.partial"));
        let mut command = cuda_command(program);
        if let Some(phase) = phase {
            command.arg(phase);
        }
        let status = command
            .args(args)
            .arg("-o")
            .arg(&temporary)
            .status()
            .unwrap_or_else(|error| panic!("compile {file_name}: {error}"));
        assert!(status.success(), "CUDA compilation failed for {file_name}");
        if portable {
            maybe_downgrade_ptx_version(&temporary);
        }
        let bytes = fs::read(&temporary).expect("read compiled kernel artifact");
        assert!(!bytes.is_empty(), "compiler produced an empty {file_name}");
        let artifact_hash = fnv1a_64(&bytes);
        let mut entry = input_key.to_vec();
        entry.extend_from_slice(&artifact_hash.to_le_bytes());
        fs::rename(&temporary, &output).expect("publish compiled kernel artifact");
        let temporary_key = self
            .out_dir
            .join(format!("{file_name}.fingerprint.partial"));
        fs::write(&temporary_key, entry).expect("write kernel cache entry");
        fs::rename(temporary_key, fingerprint).expect("publish kernel cache entry");
        self.compiled.fetch_add(1, Ordering::Relaxed);
        (file_name, artifact_hash)
    }

    fn compile_module(&self, name: &str) -> Vec<(String, u64)> {
        let portable_name = format!("{name}.portable.ptx");
        let mut artifacts = vec![self.compile_artifact(
            &self.nvcc,
            Some("--ptx"),
            &self.nvcc_args(name, "sm_75"),
            portable_name.clone(),
            true,
        )];
        for arch in &self.cubin_archs {
            let file_name = format!("{name}.{arch}.cubin");
            artifacts.push(if let Some(ptxas) = &self.ptxas {
                let mut args = vec![format!("-arch={arch}"), "-O3".to_owned()];
                push_wcoj_register_cap(&mut args, name);
                args.push(self.out_dir.join(&portable_name).display().to_string());
                self.compile_artifact(ptxas, None, &args, file_name, false)
            } else {
                self.compile_artifact(
                    &self.nvcc,
                    Some("--cubin"),
                    &self.nvcc_args(name, arch),
                    file_name,
                    false,
                )
            });
        }
        artifacts
    }
}

fn compile_kernels(
    compiler: &KernelCompiler,
    active_modules: &[&str],
    jobserver: Option<jobserver::Client>,
) -> Vec<(String, u64)> {
    let started = Instant::now();
    let mut modules = active_modules.to_vec();
    // Start large translation units early so the final worker is less likely
    // to serialize the most expensive module after all the smaller jobs.
    modules.sort_by_cached_key(|name| {
        std::cmp::Reverse(
            fs::metadata(compiler.kernels_dir.join(format!("{name}.cu")))
                .expect("read kernel source size")
                .len(),
        )
    });
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let artifacts = Mutex::new(Vec::new());
    let (sender, receiver) = mpsc::channel();
    let receiver = Mutex::new(receiver);
    let jobs = env::var("NUM_JOBS")
        .expect("Cargo must supply NUM_JOBS")
        .parse::<usize>()
        .expect("Cargo NUM_JOBS must be a positive integer")
        .max(1)
        .min(modules.len());
    let run = |index: usize| {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let compiled = compiler.compile_module(modules[index]);
            artifacts
                .lock()
                .expect("kernel result cache poisoned")
                .extend(compiled);
        }));
        if let Err(error) = result {
            failed.store(true, Ordering::Relaxed);
            std::panic::resume_unwind(error);
        }
    };
    std::thread::scope(|scope| {
        let helper = jobserver.filter(|_| jobs > 1).map(|client| {
            client
                .into_helper_thread(move |token| {
                    let _ = sender.send(token);
                })
                .expect("start Cargo job slot acquisition")
        });
        if let Some(helper) = &helper {
            for _ in 1..jobs {
                helper.request_token();
                scope.spawn(|| {
                    let _slot = match receiver.lock().expect("job slot receiver poisoned").recv() {
                        Ok(Ok(token)) => token,
                        Ok(Err(error)) => {
                            failed.store(true, Ordering::Relaxed);
                            panic!("acquire Cargo job slot: {error}");
                        }
                        Err(_) => return,
                    };
                    while !failed.load(Ordering::Relaxed) {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        if index >= modules.len() {
                            break;
                        }
                        run(index);
                    }
                });
            }
        }
        while !failed.load(Ordering::Relaxed) {
            let index = next.fetch_add(1, Ordering::Relaxed);
            if index >= modules.len() {
                break;
            }
            run(index);
        }
        // Slots can become available while the main thread compiles a large
        // kernel. The helper wakes waiting workers then, but is cancelled here
        // so an all-cache-hit build never waits for unrelated Cargo jobs.
        drop(helper);
    });
    for path in compiler
        .inputs
        .lock()
        .expect("kernel input cache poisoned")
        .keys()
    {
        if !path.starts_with(&compiler.out_dir) {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
    println!(
        "cargo:warning=CUDA artifacts: {} reused, {} compiled in {:.2}s",
        compiler.reused.load(Ordering::Relaxed),
        compiler.compiled.load(Ordering::Relaxed),
        started.elapsed().as_secs_f64()
    );
    artifacts
        .into_inner()
        .expect("kernel result cache poisoned")
}

fn write_semantic_value_schema(out_dir: &Path) {
    use xlog_ir::semantic_value::{
        SemanticValueFeedbackSchema, SEMANTIC_VALUE_ESTIMATORS, SEMANTIC_VALUE_RECEIPT_FIELDS,
        SEMANTIC_VALUE_SUPPORT_FIELDS,
    };

    let mut cuda = String::from("#pragma once\n#include <stdint.h>\nnamespace semantic_value {\n");
    for (name, fields) in [
        ("receipt", SEMANTIC_VALUE_RECEIPT_FIELDS),
        ("support", SEMANTIC_VALUE_SUPPORT_FIELDS),
    ] {
        cuda.push_str(&format!("namespace {name} {{\n"));
        for (index, field) in fields.iter().enumerate() {
            cuda.push_str(&format!("constexpr uint32_t {field}={index};\n"));
        }
        cuda.push_str(&format!("constexpr uint32_t words={};\n}}\n", fields.len()));
    }
    cuda.push_str("namespace feature {\n");
    let schema = SemanticValueFeedbackSchema::new(1).expect("semantic value feature schema");
    for field in schema.fields.iter().skip(1) {
        cuda.push_str(&format!(
            "constexpr uint32_t {}={};\n",
            field.name,
            field.offset - 9
        ));
    }
    cuda.push_str(&format!(
        "constexpr uint32_t tail_words={};\nconstexpr uint32_t estimators={};\n}}\n}}\n",
        schema.feature_width - 9,
        SEMANTIC_VALUE_ESTIMATORS.len()
    ));
    write_if_changed(out_dir.join("semantic_value_schema.cuh"), cuda)
        .expect("write semantic value kernel schema");
}

fn main() {
    // SAFETY: Cargo owns these inherited jobserver descriptors. Acquire the
    // client before opening files or starting children, and retain every extra
    // token until its worker has finished. The main thread uses Cargo's
    // implicit slot; an absent jobserver permits only serial compilation.
    let jobserver = unsafe { jobserver::Client::from_env() };
    println!("cargo:rerun-if-changed=build.rs");
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").unwrap())
        .canonicalize()
        .expect("resolve Cargo kernel output directory");
    write_semantic_transition_catalogue(&out_dir);
    write_semantic_value_schema(&out_dir);
    let semantic_policy = prepare_semantic_policy_header(&out_dir);
    let manifest_dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let kernels_dir = find_kernel_sources(&manifest_dir);
    println!("cargo:rerun-if-changed=src/kernel_manifest_data.rs");
    println!("cargo:rerun-if-changed={}", kernels_dir.display());
    println!("cargo:rerun-if-env-changed=XLOG_NO_CUDA_CHECK");
    println!("cargo:rerun-if-env-changed=XLOG_RUSTDOC_NO_CUDA");
    println!("cargo:rerun-if-env-changed=DOCS_RS");
    println!("cargo:rerun-if-env-changed=XLOG_SKIP_SEMANTIC_KERNELS");
    let build_flag = |name| {
        xlog_core::resolve_bool(None, name, false)
            .unwrap_or_else(|error| panic!("invalid CUDA build configuration: {error}"))
    };
    let skip_cuda_build = build_flag("XLOG_NO_CUDA_CHECK")
        || build_flag("XLOG_RUSTDOC_NO_CUDA")
        || build_flag("DOCS_RS");
    let skip_semantic_kernels = build_flag("XLOG_SKIP_SEMANTIC_KERNELS");
    if skip_semantic_kernels && semantic_policy {
        panic!("XLOG_SKIP_SEMANTIC_KERNELS=1 is incompatible with the semantic-policy feature");
    }
    let no_cubin = build_flag("XLOG_NO_CUBIN");
    for name in [
        "XLOG_NO_CUBIN",
        "XLOG_CUBIN_ARCHS",
        "NVCC_PATH",
        "XLOG_PTXAS_PATH",
        "XLOG_PTX_MAX_VERSION",
    ] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    let active_modules = active_kernel_modules(skip_semantic_kernels);

    println!("cargo:kernel-out-dir={}", out_dir.display());
    if skip_cuda_build {
        for entry in fs::read_dir(&out_dir).expect("read kernel output directory") {
            let entry = entry.expect("read kernel output entry");
            let file_name = entry.file_name().to_string_lossy().into_owned();
            let artifact = file_name.strip_suffix(".partial").unwrap_or(&file_name);
            let artifact = artifact.strip_suffix(".fingerprint").unwrap_or(artifact);
            if artifact.ends_with(".cubin") || artifact.ends_with(".portable.ptx") {
                fs::remove_file(entry.path()).expect("remove obsolete kernel artifact");
            }
        }
        write_embedded_kernel_data(&out_dir, &[], &[], false, Vec::new());
        return;
    }

    let nvcc_path = resolve_compiler(&find_nvcc());
    let nvcc_version = detect_nvcc_release_version(&nvcc_path);
    let cubin_archs = selected_cubin_archs(
        no_cubin,
        env::var("XLOG_CUBIN_ARCHS").ok().as_deref(),
        nvcc_version,
    );

    // Keep valid outputs. Remove only modules/targets no longer in this build
    // so staging and the wheel glob cannot collect obsolete artifacts.
    let mut expected = BTreeSet::new();
    for name in &active_modules {
        expected.insert(format!("{name}.portable.ptx"));
        for arch in &cubin_archs {
            expected.insert(format!("{name}.{arch}.cubin"));
        }
    }
    for entry in fs::read_dir(&out_dir).expect("read kernel output directory") {
        let entry = entry.expect("read kernel output entry");
        let file_name = entry.file_name().to_string_lossy().into_owned();
        let artifact = file_name.strip_suffix(".partial").unwrap_or(&file_name);
        let artifact = artifact.strip_suffix(".fingerprint").unwrap_or(artifact);
        if (artifact.ends_with(".cubin") || artifact.ends_with(".portable.ptx"))
            && (file_name.ends_with(".partial") || !expected.contains(artifact))
        {
            fs::remove_file(entry.path()).expect("remove obsolete kernel artifact");
        }
    }

    let mut compiler = KernelCompiler {
        nvcc: nvcc_path,
        nvcc_version,
        ptxas: find_ptxas_override().map(|path| resolve_compiler(&path)),
        out_dir,
        kernels_dir,
        cubin_archs,
        semantic_policy,
        compiler_key: [0; 32],
        inputs: Mutex::new(BTreeMap::new()),
        reused: AtomicUsize::new(0),
        compiled: AtomicUsize::new(0),
    };
    compiler.compiler_key = compiler.compiler_identity();
    let artifacts = compile_kernels(&compiler, &active_modules, jobserver);
    write_embedded_kernel_data(
        &compiler.out_dir,
        &active_modules,
        &compiler.cubin_archs,
        !skip_semantic_kernels,
        artifacts,
    );
}

/// Rewrite the `.version` directive of a portable PTX file to the ISA named by
/// XLOG_PTX_MAX_VERSION (no-op when unset or already lower).
fn maybe_downgrade_ptx_version(ptx_path: &Path) {
    println!("cargo:rerun-if-env-changed=XLOG_PTX_MAX_VERSION");
    let target = match env::var("XLOG_PTX_MAX_VERSION") {
        Ok(v) if !v.trim().is_empty() => v.trim().to_string(),
        _ => return,
    };
    let text = fs::read_to_string(ptx_path)
        .unwrap_or_else(|e| panic!("read PTX {}: {e}", ptx_path.display()));
    let mut out = String::with_capacity(text.len());
    let mut rewritten = false;
    for line in text.lines() {
        let trimmed = line.trim_start();
        if !rewritten && trimmed.starts_with(".version ") {
            let indent = &line[..line.len() - trimmed.len()];
            out.push_str(&format!("{indent}.version {target}\n"));
            rewritten = true;
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    fs::write(ptx_path, out)
        .unwrap_or_else(|e| panic!("write downgraded PTX {}: {e}", ptx_path.display()));
}

#[cfg(test)]
mod semantic_policy_build_tests {
    use super::*;

    #[test]
    fn supplied_policy_pin_and_namespace_control_exact_staging() {
        let directory = env::temp_dir().join(format!("xlog-policy-build-{}", std::process::id()));
        fs::create_dir(&directory).unwrap();
        let source = directory.join("input.h");
        let output = directory.join("output");
        fs::create_dir(&output).unwrap();
        let variables = [
            "CARGO_FEATURE_SEMANTIC_POLICY",
            "XLOG_SEMANTIC_POLICY_HEADER",
            "XLOG_SEMANTIC_POLICY_SHA256",
            "XLOG_SEMANTIC_POLICY_NAMESPACE",
        ];
        let original = variables.map(|name| (name, env::var_os(name)));
        let result = std::panic::catch_unwind(|| {
            env::set_var(variables[0], "1");
            env::set_var(variables[1], &source);
            let mut identities = std::collections::HashSet::new();
            for (namespace, bytes) in [
                (
                    "first_policy::numeric",
                    b"// first pinned numerical policy\n".as_slice(),
                ),
                (
                    "second_policy::numeric",
                    b"// second pinned numerical policy\n".as_slice(),
                ),
            ] {
                fs::write(&source, bytes).unwrap();
                let pin = catalogue_sha256(bytes)
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>();
                env::set_var(variables[2], pin.to_uppercase());
                env::set_var(variables[3], namespace);
                assert!(prepare_semantic_policy_header(&output));
                let identity = fs::read(output.join("semantic_policy_identity.rs")).unwrap();
                assert!(identities.insert(identity.clone()));
                env::set_var(variables[3], "alternate_policy::numeric");
                assert!(prepare_semantic_policy_header(&output));
                assert!(identities
                    .insert(fs::read(output.join("semantic_policy_identity.rs")).unwrap()));
                env::set_var(variables[3], namespace);
                assert!(prepare_semantic_policy_header(&output));
                assert_eq!(
                    fs::read(output.join("semantic_policy_identity.rs")).unwrap(),
                    identity
                );
                assert_eq!(
                    fs::read(output.join("semantic_policy_numeric.h")).unwrap(),
                    bytes
                );
                let binding =
                    fs::read_to_string(output.join("semantic_policy_selection.cuh")).unwrap();
                assert!(binding.contains(&format!("namespace model_policy = ::{namespace};")));
                fs::write(&source, b"changed after policy pinning").unwrap();
                assert!(
                    std::panic::catch_unwind(|| prepare_semantic_policy_header(&output)).is_err()
                );
                assert_eq!(
                    fs::read(output.join("semantic_policy_numeric.h")).unwrap(),
                    bytes
                );
                fs::write(&source, bytes).unwrap();
                for invalid in ["", "abc", &"0".repeat(64), &"g".repeat(64)] {
                    env::set_var(variables[2], invalid);
                    assert!(
                        std::panic::catch_unwind(|| prepare_semantic_policy_header(&output))
                            .is_err()
                    );
                }
                env::set_var(variables[2], &pin);
                for invalid in [
                    "",
                    "a:b",
                    "a::",
                    "::a",
                    "1name",
                    "a; namespace injected",
                    "a\n#error injected",
                ] {
                    env::set_var(variables[3], invalid);
                    assert!(
                        std::panic::catch_unwind(|| prepare_semantic_policy_header(&output))
                            .is_err()
                    );
                }
                env::set_var(variables[3], namespace);
                for required in [variables[1], variables[2], variables[3]] {
                    let value = env::var_os(required).unwrap();
                    env::remove_var(required);
                    assert!(
                        std::panic::catch_unwind(|| prepare_semantic_policy_header(&output))
                            .is_err()
                    );
                    env::set_var(required, value);
                }
            }
            let fixture = include_str!("tests/semantic_policy_abi.h");
            let translation_unit = directory.join("binding.cpp");
            fs::write(
                &translation_unit,
                "#include \"semantic_policy_binding.cuh\"\n",
            )
            .unwrap();
            for (header, namespace, accepted) in [
                (fixture.to_owned(), "supplied_policy::numeric", true),
                (
                    fixture.replace("supplied_policy", "other_policy"),
                    "other_policy::numeric",
                    true,
                ),
                (
                    fixture.replace("abi_version = 4", "abi_version = 3"),
                    "supplied_policy::numeric",
                    false,
                ),
                (
                    fixture.replace("width = 128", "width = 64"),
                    "supplied_policy::numeric",
                    false,
                ),
                (
                    fixture.replace("field_count = 18", "field_count = 17"),
                    "supplied_policy::numeric",
                    false,
                ),
                (
                    fixture.replace("std::uint32_t cardinality", "std::uint64_t cardinality"),
                    "supplied_policy::numeric",
                    false,
                ),
                (
                    fixture.replace("ScalarWorkTally* work;", "void* work;"),
                    "supplied_policy::numeric",
                    false,
                ),
                (
                    fixture.replace("void readout_scores(", "int readout_scores("),
                    "supplied_policy::numeric",
                    false,
                ),
                (
                    fixture.replace("void advance_vjp(", "void missing_vjp("),
                    "supplied_policy::numeric",
                    false,
                ),
                (
                    fixture.replace("void domain_advance_vjp(", "void missing_domain_vjp("),
                    "supplied_policy::numeric",
                    false,
                ),
            ] {
                fs::write(&source, header.as_bytes()).unwrap();
                let pin = catalogue_sha256(header.as_bytes())
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>();
                env::set_var(variables[2], &pin);
                env::set_var(variables[3], namespace);
                assert!(prepare_semantic_policy_header(&output));
                let compilation = Command::new(env::var_os("CXX").unwrap_or_else(|| "c++".into()))
                    .args(["-std=c++17", "-fsyntax-only", "-I"])
                    .arg(&output)
                    .arg("-I")
                    .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels"))
                    .arg(&translation_unit)
                    .output()
                    .unwrap();
                assert_eq!(
                    compilation.status.success(),
                    accepted,
                    "{}",
                    String::from_utf8_lossy(&compilation.stderr)
                );
            }
            env::remove_var(variables[0]);
            for variable in &variables[1..] {
                env::remove_var(variable);
            }
            assert!(!prepare_semantic_policy_header(&output));
            assert!(
                identities.insert(fs::read(output.join("semantic_policy_identity.rs")).unwrap())
            );
        });
        for (name, value) in original {
            match value {
                Some(value) => env::set_var(name, value),
                None => env::remove_var(name),
            }
        }
        fs::remove_dir_all(&directory).unwrap();
        result.unwrap();
    }

    #[test]
    fn cubin_targets_follow_the_effective_build_settings() {
        let version = Some((12, 8));
        let requested = Some(" sm_90, sm_80,sm_90, ");
        assert_eq!(
            selected_cubin_archs(false, requested, version),
            ["sm_90", "sm_80"]
        );
        assert!(selected_cubin_archs(true, requested, version).is_empty());
        assert!(selected_cubin_archs(false, Some(""), version).is_empty());
        assert_eq!(
            selected_cubin_archs(false, None, version),
            default_cubin_archs_for_version(version)
        );
    }

    #[test]
    fn nvcc_release_parsing_and_default_cubin_arch_selection() {
        assert_eq!(
            parse_nvcc_release_version(
                "nvcc: NVIDIA (R) Cuda compiler driver\nCuda compilation tools, release 12.4, V12.4.131\n"
            ),
            Some((12, 4))
        );
        assert_eq!(
            parse_nvcc_release_version("Cuda compilation tools, release 12.8, V12.8.61"),
            Some((12, 8))
        );
        assert_eq!(
            parse_nvcc_release_version("Cuda compilation tools, release 13.0, V13.0.48"),
            Some((13, 0))
        );
        assert_eq!(parse_nvcc_release_version("unknown"), None);

        assert_eq!(
            default_cubin_archs_for_version(Some((12, 4))),
            vec!["sm_80", "sm_89", "sm_90"]
        );
        assert_eq!(
            default_cubin_archs_for_version(Some((12, 8))),
            vec!["sm_80", "sm_89", "sm_90", "sm_100", "sm_120"]
        );
        assert_eq!(
            default_cubin_archs_for_version(Some((13, 0))),
            vec!["sm_80", "sm_89", "sm_90", "sm_100", "sm_120"]
        );
        assert_eq!(
            default_cubin_archs_for_version(None),
            vec!["sm_80", "sm_89", "sm_90"]
        );

        let all = active_kernel_modules(false);
        let core_only = active_kernel_modules(true);
        assert_eq!(all.len() - core_only.len(), 8);
        assert!(core_only.iter().all(|name| !is_semantic_module(name)));
        assert!(core_only.contains(&"join"));
        assert!(core_only.contains(&"wcoj"));
        assert!(core_only.contains(&"tensor"));

        for unsupported in [None, Some((12, 4)), Some((12, 8)), Some((12, 9))] {
            assert!(!nvcc_supports_frandom_seed(unsupported));
            let mut args = Vec::new();
            push_common_nvcc_options(&mut args, "join", unsupported);
            assert_eq!(args, vec!["--std=c++17"]);
        }
        for supported in [Some((13, 0)), Some((13, 1)), Some((14, 0))] {
            assert!(nvcc_supports_frandom_seed(supported));
            let mut args = Vec::new();
            push_common_nvcc_options(&mut args, "join", supported);
            assert_eq!(args, vec!["--std=c++17", "--frandom-seed=xlog-join"]);
        }
    }
}
