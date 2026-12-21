use std::path::Path;

fn main() {
    pyxlog_build::emit_build_info();

    // Maturin places pyproject.toml and its Python package at the archive root.
    let project = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .find(|dir| dir.join("pyproject.toml").is_file())
        .expect("pyxlog requires its Python project directory");
    println!("cargo:rustc-env=PYXLOG_PROJECT_DIR={}", project.display());
}
