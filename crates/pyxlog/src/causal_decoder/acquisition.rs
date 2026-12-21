//! Contextual wire restrictions and shared resource admission before token choice.

use std::borrow::Cow;
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::{Arc, Mutex};

use pyo3::{exceptions::PyValueError, prelude::*, types::PyBytes};
use serde::de::{DeserializeSeed, Error, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::ser::{SerializeMap, SerializeSeq};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use xlog_ir::tensor::{
    TensorOperation, TensorOutputDependencies, TensorParameter, TensorProgram, TensorSignature,
    TensorValueIdentity,
};
use xlog_logic::ast::FuncDef;

mod expression_nodes;
mod rows;
mod typed;
use xlog_world_model::causal_decoder::acquired::{
    definition_usage, ACQUIRED_NODES, ACQUIRED_SCALARS, ACQUIRED_SOURCE_BYTES, ACQUIRED_WIDTH,
    FEATURE_OUTPUT_CONTRACT,
};

const LANGUAGE: &str = "xlog-contextual-acquisition-v1";
const ORDERED_LANGUAGE: &str = "xlog-contextual-acquisition-v2";
const OPERAND_LANGUAGE: &str = "xlog-contextual-acquisition-v3";
const TYPED_LANGUAGE: &str = "xlog-contextual-acquisition-v4";
const PLANNED_LANGUAGE: &str = "xlog-contextual-acquisition-v5";
const SINGLE_OPERATION_LANGUAGE: &str = "xlog-contextual-acquisition-v6";
const NUMERICAL_ROWS_LANGUAGE: &str = "xlog-contextual-acquisition-v7";
const CONTEXT_ENTRY_ROWS_LANGUAGE: &str = "xlog-contextual-acquisition-v8";
const CANONICAL_ENTRY_LANGUAGE: &str = "xlog-contextual-acquisition-v9";
const INTENT_LANGUAGE: &str = "xlog-contextual-acquisition-v10";
const ENTRY_BUDGET_LANGUAGE: &str = "xlog-contextual-acquisition-v11";
const OUTPUT_DEPENDENCY_LANGUAGE: &str = "xlog-contextual-acquisition-v12";
const FRONTIER_COMPLETION_LANGUAGE: &str = "xlog-contextual-acquisition-v13";
const TYPED_COMPLETION_LANGUAGE: &str = "xlog-contextual-acquisition-v14";
const ENTRY_PARAMETER_LANGUAGE: &str = "xlog-contextual-acquisition-v15";
const REQUIRED_PARAMETER_LANGUAGE: &str = "xlog-contextual-acquisition-v16";
const COUNT_PREFIX_LANGUAGE: &str = "xlog-contextual-acquisition-v17";
const COMPACT_INDICES_LANGUAGE: &str = "xlog-contextual-acquisition-v18";
const COMPACT_METADATA_LANGUAGE: &str = "xlog-contextual-acquisition-v19";
const RETAINED_REFERENCE_LANGUAGE: &str = "xlog-contextual-acquisition-v20";
const TOKEN_BUDGET_LANGUAGE: &str = "xlog-contextual-acquisition-v21";
const SELF_DELIMITED_LANGUAGE: &str = "xlog-contextual-acquisition-v22";
const TOKEN_ROW_CAPACITY_LANGUAGE: &str = "xlog-contextual-acquisition-v23";
const NAMED_BODY_LANGUAGE: &str = "xlog-contextual-acquisition-v24";
const EXPRESSION_LANGUAGE: &str = "xlog-contextual-acquisition-v25";
const EXPRESSION_PREREQUISITE_LANGUAGE: &str = "xlog-contextual-acquisition-v26";
const EXPRESSION_ANCESTOR_LANGUAGE: &str = "xlog-contextual-acquisition-v27";
const PARTIAL_EXPRESSION_LANGUAGE: &str = "xlog-contextual-acquisition-v28";
const EXPRESSION_NODE_LANGUAGE: &str = "xlog-contextual-acquisition-v29";
const EXPRESSION_REFERENCE_LANGUAGE: &str = "xlog-contextual-acquisition-v30";
const VALUE_DEPENDENCY_LANGUAGE: &str = "xlog-contextual-acquisition-v31";
const TYPED_COLLECTION_LANGUAGE: &str = "xlog-contextual-acquisition-v32";
const COLLECTION_CHOICE_LANGUAGE: &str = "xlog-contextual-acquisition-v33";
const PREDICATE_DEPENDENCY_LANGUAGE: &str = "xlog-contextual-acquisition-v34";
const FINITE_FEATURE_LANGUAGE: &str = "xlog-contextual-acquisition-v35";
const COUNTED_EXPRESSION_LANGUAGE: &str = "xlog-contextual-acquisition-v36";
const SCALAR_RESOURCE_LANGUAGE: &str = "xlog-contextual-acquisition-v37";
const SOURCE_ROOT_OWNER_LANGUAGE: &str = "xlog-contextual-acquisition-v38";
const NECESSARY_CONTINUATION_LANGUAGE: &str = "xlog-contextual-acquisition-v39";
const REJECTION_FEEDBACK_LANGUAGE: &str = "xlog-contextual-acquisition-v40";
const SELF_DELIMITED_FEEDBACK_LANGUAGE: &str = "xlog-contextual-acquisition-v41";
const SCAN_SIGNATURE_LANGUAGE: &str = "xlog-contextual-acquisition-v42";
const PARTIAL_DEPENDENCY_LANGUAGE: &str = "xlog-contextual-acquisition-v43";
const FEATURE_ROWS_LANGUAGE: &str = "xlog-contextual-acquisition-v44";
const OPEN_ROW_LANGUAGE: &str = "xlog-contextual-acquisition-v45";
const MATRIX_PRODUCT_LANGUAGE: &str = "xlog-contextual-acquisition-v46";
const FORMAL_INPUT_LANGUAGE: &str = "xlog-contextual-acquisition-v47";
const PARAMETER_VALUE_LANGUAGE: &str = "xlog-contextual-acquisition-v48";
const BOUNDED_NODE_LANGUAGE: &str = "xlog-contextual-acquisition-v49";
const BOUNDED_ACQUISITION_NODES: usize = 32;
pub(super) const NUMERICAL_ROWS_ENCODING: &str = rows::ENCODING;
pub(super) const CONTEXT_ENTRY_ROWS_ENCODING: &str = rows::CONTEXT_ENTRY_ENCODING;
pub(super) const INTENT_ROWS_ENCODING: &str = rows::INTENT_ENCODING;
pub(super) const COMPACT_INDICES_ROWS_ENCODING: &str = rows::COMPACT_INDICES_ENCODING;
pub(super) const COMPACT_METADATA_ROWS_ENCODING: &str = rows::COMPACT_METADATA_ENCODING;
pub(super) const SELF_DELIMITED_ROWS_ENCODING: &str = rows::SELF_DELIMITED_ENCODING;
pub(super) const NAMED_BODY_ROWS_ENCODING: &str = rows::NAMED_BODY_ENCODING;
pub(super) const FEATURE_ROWS_ENCODING: &str = "numerical-rows-v8";
pub(super) const OPEN_ROW_ENCODING: &str = "numerical-rows-v9";
pub(super) const MATRIX_PRODUCT_ENCODING: &str = "numerical-rows-v10";
pub(super) const FORMAL_INPUT_ENCODING: &str = "numerical-rows-v11";
pub(super) const PARAMETER_VALUE_ENCODING: &str = "numerical-rows-v12";
pub(super) const BOUNDED_NODE_ENCODING: &str = "numerical-rows-v13";
pub(super) const NUMERICAL_EXPRESSIONS_ENCODING: &str = rows::expressions::ENCODING;
pub(super) const EXPRESSION_REFERENCES_ENCODING: &str = rows::expressions::REFERENCE_ENCODING;
pub(super) const VALUE_DEPENDENCIES_ENCODING: &str = "numerical-expressions-v3";
pub(super) const PREDICATE_DEPENDENCIES_ENCODING: &str = "numerical-expressions-v4";
pub(super) const FINITE_FEATURE_ENCODING: &str = "numerical-expressions-v5";
pub(super) const COUNTED_EXPRESSION_ENCODING: &str = "numerical-expressions-v6";
const WIRE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/",
    env!("PYXLOG_PROJECT_DIR"),
    "/python/pyxlog/acquired_funcdef_wire_v1.schema.json"
));

fn wire_schema(matrix_product: bool) -> PyResult<Value> {
    let mut schema: Value = serde_json::from_str(WIRE).map_err(value_error)?;
    if !matrix_product {
        schema["$defs"]["TensorOperation"]["oneOf"]
            .as_array_mut()
            .unwrap()
            .retain(|operation| operation["properties"]["operation"]["const"] != "matmul");
    }
    Ok(schema)
}

fn integer(minimum: usize, maximum: usize) -> Value {
    json!({"type": "integer", "minimum": minimum, "maximum": maximum})
}

fn maximum_width(context: &Value) -> usize {
    (context["signature"]["input_width"].as_u64().unwrap() as usize)
        .max(context["vocabulary"].as_u64().unwrap() as usize)
        .max(ACQUIRED_SCALARS)
}

/// The bounded source contract narrows only newly acquired definitions.
pub(super) fn bound_acquisition_nodes(context: &mut Value) {
    context["limits"]["nodes"] = json!(BOUNDED_ACQUISITION_NODES);
}

fn node_limit(context: &Value) -> usize {
    context["limits"]["nodes"].as_u64().unwrap() as usize
}

/// Specialize the sole wire schema with the native model's actual ABI/registry.
pub(super) fn language(
    mut context: Value,
    version: usize,
    raw_token_ids: Option<Vec<u32>>,
) -> PyResult<String> {
    if !matches!(version, 1..=49) {
        return Err(value_error(
            "unsupported native acquisition language version",
        ));
    }
    if version == 49 {
        bound_acquisition_nodes(&mut context);
    }
    let nodes = node_limit(&context);
    let mut schema = wire_schema(version >= 46)?;
    schema["$id"] = json!("https://xlog.md/schemas/acquired-funcdef-context/v1");
    schema["description"] = json!(
        "Contextual acquisition wire language. The native prefix mask additionally enforces cumulative new scalar/node/source budgets. Native compilation owns remaining shape, reference, reachability and causal checks."
    );
    let vocabulary = context["vocabulary"].as_u64().unwrap() as usize;
    if version >= 2 {
        let tokens = raw_token_ids.ok_or_else(|| {
            value_error("ordered acquisition requires an explicit raw-token alphabet")
        })?;
        raw_alphabet(&tokens, vocabulary)?;
        context["raw_token_ids"] = json!(tokens);
    } else if raw_token_ids.is_some() {
        return Err(value_error(
            "a raw-token alphabet requires acquisition language version 2, 3 or 4",
        ));
    }
    let max_context = context["max_context"].as_u64().unwrap() as usize;
    let maximum_width = maximum_width(&context);
    let function_name = json!({"type": "string", "pattern": format!(
        "^{}[a-zA-Z_][a-zA-Z0-9_]{{0,63}}$", context["function_prefix"].as_str().unwrap())});
    let parameter_name = json!({"type": "string", "pattern": format!(
        "^{}[a-zA-Z_][a-zA-Z0-9_]{{0,63}}$", context["parameter_prefix"].as_str().unwrap())});
    schema["properties"]["entrypoint"] = json!({"const": context["entrypoint"]});
    schema["properties"]["definitions"] = json!({
        "type": "array", "minItems": 1, "maxItems": nodes,
        "prefixItems": [{"$ref": "#/$defs/EntryFuncDef"}], "items": {"$ref": "#/$defs/FuncDef"},
    });
    if version >= 4 {
        // Helper names extend the entry's function namespace, so they cannot
        // match the entry's exact name. This union is disjoint without oneOf.
        schema["properties"]["definitions"] = json!({
            "type": "array", "minItems": 1, "maxItems": nodes,
            "items": {"anyOf": [{"$ref": "#/$defs/FuncDef"}, {"$ref": "#/$defs/EntryFuncDef"}]},
        });
    }
    let defs = &mut schema["$defs"];
    defs["Index"] = integer(0, nodes - 1);
    defs["Width"] = integer(1, maximum_width);
    defs["TokenId"] = integer(0, vocabulary - 1);
    if version >= 2 {
        defs["TokenId"] = json!({"enum": context["raw_token_ids"]});
    }
    defs["FunctionElement"]["enum"] = json!(["u32", "f32"]);
    defs["FunctionDimension"]["oneOf"][0]["properties"]["size"] = json!({"$ref": "#/$defs/Width"});
    defs["FunctionDimension"]["oneOf"][1]["properties"]["maximum"] = json!({"const": max_context});
    // All acquired signatures are tensor-valued; helper ABI equality is still
    // checked by the same FuncDef registration that admits the final body.
    defs["FunctionType"] = defs["FunctionType"]["oneOf"][1].clone();
    defs["FunctionType"]["properties"]["dimensions"]["minItems"] = json!(1);
    defs["FunctionType"]["properties"]["dimensions"]["maxItems"] = json!(2);
    defs["OptionalFunctionType"] = json!({"$ref": "#/$defs/FunctionType"});
    defs["FuncParam"]["required"] = json!(["name", "typ"]);
    defs["FuncParam"]["properties"]["name"]["minLength"] = json!(1);
    defs["FuncParam"]["properties"]["name"]["maxLength"] = json!(64);
    defs["FuncDef"]["properties"]["name"] = function_name.clone();
    defs["FuncDef"]["properties"]["params"]["maxItems"] = json!(nodes + 1);
    defs["FuncDef"]["properties"]["is_private"] = json!({"const": false});
    defs["FuncDef"]["required"] = if version >= 4 {
        json!(["name", "body", "params", "return_type", "is_private"])
    } else {
        json!(["name", "params", "return_type", "body", "is_private"])
    };
    for signature in defs["TensorSignature"]["oneOf"].as_array_mut().unwrap() {
        let properties = &mut signature["properties"];
        properties["output_width"] = json!({"$ref": "#/$defs/Width"});
        if properties.get("input_width").is_some() {
            properties["input_width"] = json!({"$ref": "#/$defs/Width"});
        } else {
            properties["input_widths"]["items"] = json!({"$ref": "#/$defs/Width"});
            properties["input_widths"]["maxItems"] = json!(nodes);
        }
    }
    let mut parameter = defs["TensorParameter"].clone();
    parameter["properties"]["name"] = parameter_name;
    parameter["properties"]["shape"] = json!({"type": "array", "minItems": 1, "maxItems": 2,
        "items": integer(1, ACQUIRED_SCALARS)});
    parameter["properties"]["float32"] = json!({"const": true});
    let mut choices = vec![parameter];
    choices.extend(
        context["parameters"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| json!({"const": value})),
    );
    defs["TensorParameter"] = json!({"anyOf": choices});
    let mut callees = vec![function_name];
    let retained = context["callees"]
        .as_object()
        .unwrap()
        .keys()
        .collect::<Vec<_>>();
    if !retained.is_empty() {
        callees.push(json!({"enum": retained}));
    }
    defs["Callee"] = json!({"anyOf": callees});
    for operation in defs["TensorOperation"]["oneOf"].as_array_mut().unwrap() {
        let properties = &mut operation["properties"];
        match properties["operation"]["const"].as_str().unwrap() {
            "zeros" => properties["columns"] = json!({"$ref": "#/$defs/Width"}),
            "token_indicators" => {
                properties["token_ids"]["minItems"] = json!(1);
                if version >= 2 {
                    properties["token_ids"]["maxItems"] =
                        json!(context["raw_token_ids"].as_array().unwrap().len());
                    // Distinctness belongs to TokenIds below. The strict
                    // pinned grammar engine does not implement uniqueItems.
                }
            }
            "gather_columns" => {
                properties["indices"]["items"] = integer(0, maximum_width - 1);
                properties["indices"]["minItems"] = json!(1);
            }
            "call" | "scan" => {
                properties["function"] = json!({"$ref": "#/$defs/Callee"});
                if properties.get("max_steps").is_some() {
                    properties["max_steps"] = integer(1, max_context);
                } else {
                    // Retained callees keep their arity; references emit no nodes.
                    properties["arguments"]["maxItems"] = json!(ACQUIRED_NODES);
                }
            }
            _ => {}
        }
    }
    let program = &mut defs["TensorProgram"]["properties"];
    program["vocabulary"] = json!({"const": vocabulary});
    program["max_context"] = json!({"const": max_context});
    program["parameters"]["maxItems"] = json!(nodes);
    program["operations"]["minItems"] = json!(1);
    program["operations"]["maxItems"] = json!(nodes);
    if version >= 5 {
        defs["TensorProgram"]["required"] = json!([
            "signature",
            "parameters",
            "output",
            "operations",
            "vocabulary",
            "max_context"
        ]);
    }
    let mut entry_program = defs["TensorProgram"].clone();
    entry_program["properties"]["signature"] = json!({"const": context["signature"]});
    if version >= 2 {
        // The entry's numeric ABI comes from TensorSignature, not the global
        // operation count or the number of formal parameters (tokens included).
        let signature: TensorSignature =
            serde_json::from_value(context["signature"].clone()).map_err(value_error)?;
        let arguments = signature.arguments(1).map_err(value_error)?.len();
        let mut operations = defs["TensorOperation"].clone();
        for operation in operations["oneOf"].as_array_mut().unwrap() {
            let properties = &mut operation["properties"];
            if properties["operation"]["const"] == "argument" {
                properties["argument"] = integer(0, arguments - 1);
            }
        }
        defs["EntryTensorOperation"] = operations;
        entry_program["properties"]["operations"]["items"] =
            json!({"$ref": "#/$defs/EntryTensorOperation"});
    }
    let mut entry = defs["FuncDef"].clone();
    entry["properties"]["name"] = json!({"const": context["entrypoint"]});
    entry["properties"]["params"] = json!({"const": context["params"]});
    entry["properties"]["return_type"] = json!({"const": context["return_type"]});
    entry["properties"]["body"]["properties"]["Numerical"] = entry_program;
    defs["EntryFuncDef"] = entry;
    if version >= 2 {
        schema["$id"] = json!(format!(
            "https://xlog.md/schemas/acquired-funcdef-context/v{version}"
        ));
        schema["description"] = json!(
            "Ordered contextual acquisition. Properties follow the canonical required-field order: signature and parameters before operations, operation tag before operands. The native prefix mask additionally bounds arguments by the actual signature, parameter references by declarations, and value/output references by preceding operations. Native compilation owns remaining type, shape, call and causal checks."
        );
        if version >= 3 {
            schema["description"] = json!(format!(
                "{} The native prefix mask also restricts operation names, including unfinished byte-token spellings, to operations whose mandatory numeric references have a nonempty available extent.",
                schema["description"].as_str().unwrap()
            ));
        }
        if version >= 4 {
            schema["description"] = json!(format!(
                "{} Definitions precede their callers and the entry is last. Typed operand choices and outputs use canonical operation inference at one and maximum context length with known callee signatures. Numerical bodies precede formal parameters and return types, whose canonical serialization comes from FuncDef::numerical_types. Entry closure requires actual callers for every new definition and constant. This is not a guarantee of termination or usefulness.",
                schema["description"].as_str().unwrap()
            ));
        }
        if version >= 5 {
            schema["description"] = json!(format!(
                "{} Each numerical body chooses output before operations, within the remaining shared node allowance. Output p requires exactly p+1 operations; slot p must match the canonical signature output at both context lengths. Earlier slots retain typed choices. This output-last search restriction does not guarantee completion within a token budget.",
                schema["description"].as_str().unwrap()
            ));
        }
        if version >= 6 {
            schema["description"] = json!(format!(
                "{} Output zero is available only when canonical prospective inference on the empty body admits a final operation using the declared parameters, known callees and raw-token alphabet. Positive output indices keep the same domain; this does not establish whole-body reachability.",
                schema["description"].as_str().unwrap()
            ));
        }
        if version >= 7 {
            rows::schema(
                &mut schema,
                version >= 8,
                version >= 10,
                version >= 18,
                nodes,
            );
            if version >= 19 {
                rows::metadata::schema(&mut schema, &context, version >= 22, version >= 24);
            }
            if (25..=43).contains(&version) {
                rows::expressions::schema(
                    &mut schema,
                    &operation_fields(false)?,
                    version >= 30,
                    (36..=40).contains(&version),
                );
            }
            if (26..=43).contains(&version) {
                schema["description"] = json!(format!(
                    "{} Before committing even an unfinished parent tag, its canonical required fields must have nonempty already-known function, formal-argument, closed physical-parameter and raw-token domains. The same canonical tag-prefix matcher intersects the existing catalogue with these resource facts and any selected function-symbol prefix. Child-value operands and Call arguments remain unknown future expressions, never missing preceding SSA values. Closed children and selected scalar tails retain the existing canonical typed owner; this prerequisite check does not infer child shapes or prove whole-tree completion or usefulness.",
                    schema["description"].as_str().unwrap()
                ));
            }
            if (27..=43).contains(&version) {
                schema["description"] = json!(format!(
                    "{} Prospective expression operations also pass the existing canonical typed admission through source-selected ancestors whose other child operands and required scalar/array fields are known. The exact active child slot receives the trial result; unknown sibling expressions or scalar/array tails stop this local check optimistically. A fully known chain reaches the current definition's existing output shape, usage and dependency contract. Checks precede partial tags, scalar/index decimals and generic completion-cache answers, without inserting source operations or charging already-open parents twice. This is a necessary local constraint, not a whole-tree witness or a usefulness guarantee.",
                    schema["description"].as_str().unwrap()
                ));
            }
            if (28..=43).contains(&version) {
                schema["description"] = json!(format!(
                    "{} Canonical partial shape constraints additionally propagate through selected ancestors with unknown sibling expressions and scalar tails. Elementwise/Select equal extents, Tanh/Finite preservation, Broadcast one-row input and Gather row preservation share the concrete IR inference owner. Unknown slots stay free; only contradictory known facts reject a tag, operand or decimal extension. Unrepresented relations remain conservative, with existing prerequisites and concrete typed continuation unchanged. No future SSA value, scalar default, source node, graph search or completion witness is supplied.",
                    schema["description"].as_str().unwrap()
                ));
            }
            if (29..=43).contains(&version) {
                schema["description"] = json!(format!(
                    "{} The shared source reader also reserves every mandatory unopened child occurrence, remaining source-compatible Call argument and future entry root against the global 64-node allowance. Closed children and an active child already represented by an open frame are not charged twice. Partial tags and callee prefixes retain only compatible catalogue domains within this necessary bound. A future hole needs at least two nodes only when canonical candidate inference at both context lengths proves that no zero-child source operation can match its partial type; otherwise its lower bound is one. This reservation selects no node, operand or graph, grants no CSE discount, and does not prove a complete or useful tree.",
                    schema["description"].as_str().unwrap()
                ));
            }
            if (30..=43).contains(&version) {
                schema["description"] = json!(format!(
                    "{} Only child value slots admit explicit model-selected references to preceding closed operations in the current body. Both context lengths and the same partial/known ancestor continuation constrain the decimal domain. Unfinished reference occurrences are charged once even without an operation frame. Future reference-capable holes keep a conservative one-source-node minimum: an earlier unfinished sibling may still supply their referenced value. A missing matching value now does not exclude a later reference. No future ID or value is supplied, and root operations retain the last-postorder output contract.",
                    schema["description"].as_str().unwrap()
                ));
            }
            if (31..=43).contains(&version) {
                schema["description"] = json!(format!(
                    "{} The explicit value-aware dependency contract propagates canonical SSA/formal identities and proven positive zeros through copy operations and calls. Select with identical proven branches carries branch dependencies without its condition; a proven zero condition selects the negative branch. Unknown arithmetic and parameter values stay unknown. These same facts govern prospective choices, existing-value references, callee summaries and final native admission without rewriting operations or proving general nonconstancy or usefulness.",
                    schema["description"].as_str().unwrap()
                ));
            }
            if (32..=43).contains(&version) {
                schema["description"] = json!(format!(
                    "{} Selected literal numeric arrays also reserve their proven minimum remaining coordinates, separators and unfinished decimal tail in the same ordered suffix bound. The shared canonical partial shape owner derives widths at both context lengths; unknown relations stay optimistic. A consumed comma requires another element even without a stronger typed width. Original-source form, existing ancestor closures, future entry and paid EOS share one projection, without double-charging active elements or imposing literal syntax on unselected descriptors. This necessary subsequence coverage is not an exact grammar-coupled token-fit or usefulness witness.",
                    schema["description"].as_str().unwrap()
                ));
            }
            if (33..=43).contains(&version) {
                schema["description"] = json!(format!(
                    "{} Future numeric collection fields also reserve their literal-or-descriptor alternatives through the same complete ordered suffix. The shared tag-prefix/domain matcher applies these obligations once a tag is uniquely known, even before its closing quote, separator or child commitment. Each parent uses its own selected fields and the canonical partial shape continuation at both lengths; ambiguous domains and unknown relations retain optimistic bounds. Branch frontiers preserve token spellings crossing field and ancestor boundaries, with a single paid EOS. Selected forms keep their existing cursor and descriptor owners without double charging. This finite structural relaxation selects no source or graph and does not prove grammar-coupled fit or usefulness.",
                    schema["description"].as_str().unwrap()
                ));
            }
            if (34..=43).contains(&version) {
                schema["description"] = json!(format!(
                    "{} Numerical-expressions-v4 explicitly selects output-dependencies-v3 with the same authored tuples and references. A separate query-local proof tracks values restricted to signed zero or NaN through zero products, addition, Tanh and copying. Such a Select condition can never satisfy the executable strict >0 predicate, so only its negative branch contributes output dependencies. Arithmetic dependencies and numeric identities remain unchanged; equal predicate proofs never establish equal values. Prefix trials, completion memo keys, complete decoding and original-source fork share this mode. The proof is not exported in the unchanged five-field callee records; opaque callees remain unknown. Historical modes, kernels and gradients are unchanged. This necessary analysis does not prove general nonconstancy or usefulness.",
                    schema["description"].as_str().unwrap()
                ));
            }
            if (35..=43).contains(&version) {
                schema["description"] = json!(format!(
                    "{} Numerical-expressions-v5 explicitly selects entry_output_contract=possible-finite-nonzero-v1. In addition to the existing entry requirements, the returned entry must not be proven entirely signed zero or NaN: finite output and a freshly zero-initialized projection cannot learn a nonzero feature contribution from that class. Unknown proofs and zero-valued children or helpers remain admissible. The same canonical proof-only transfer follows every selected parent through unknown sibling, scalar and index fields, then serves typed trials, references, completion shortcuts, complete decoding and original-source fork. The private entry rule is scoped in completion memoization and is not exported in callee records. Historical modes, source budgets, kernels, gradients, initialization and charged work are unchanged. This necessary condition does not prove usefulness or bitwise model equivalence.",
                    schema["description"].as_str().unwrap()
                ));
            }
            if (37..=40).contains(&version) {
                schema["description"] = json!(format!(
                    "{} Numerical-expressions-v6 retains the model-authored exact lowered count. Before committing a Linear parent or scalar weight choice, canonical partial inference intersects its input/result constraints with actual closed physical matrix declarations. A vector remains a valid Parameter source but cannot serve as a Linear matrix. Unknown weight alternatives retain only shared necessary constraints; no weight, activation shape, SSA value or child expression is supplied. The same source-local owner serves partial tags, ancestors, references and scalar choices. Historical modes remain unchanged; this necessary domain check does not guarantee completion or usefulness.",
                    schema["description"].as_str().unwrap()
                ));
            }
            if (38..=40).contains(&version) {
                schema["description"] = json!(format!(
                    "{} The pending source root carries its actual definition index. Its early exact-count source reservation applies only while reading that definition's output, not while rereading a closed helper. Cumulative source usage, other pending roots, exact counts and original-ID/EOS obligations remain unchanged. This owner correction does not guarantee entry admission or usefulness.",
                    schema["description"].as_str().unwrap()
                ));
            }
            if (39..=40).contains(&version) {
                schema["description"] = json!(format!(
                    "{} Prefix continuation uses the existing necessary producer, dependency-frontier, row and shape bounds without constructing hypothetical future graphs. Source-selected tags, scalars, ancestors, references and exact counts retain their checks. A prefix may still reach a dead end; the actual completed graph must satisfy all canonical output, dependency and feature requirements. Historical prefix modes retain their original completion search.",
                    schema["description"].as_str().unwrap()
                ));
            }
        }
        if version >= 9 {
            schema["description"] = json!(format!(
                "{} Entry formal-type prefixes use FuncDef::numerical_types and its struct serialization, matching the compact codec and helper ABI owner.",
                schema["description"].as_str().unwrap()
            ));
        }
        if version == 11 {
            schema["description"] = json!(format!(
                "{} Entry plans and prospective operations must leave enough rows for every required root helper call and new physical parameter read, reserving a separate result row when none of the remaining obligations can have the required output shape. This necessary lower bound neither supplies operands nor guarantees completion or usefulness.",
                schema["description"].as_str().unwrap()
            ));
        }
        if version >= 12 {
            schema["description"] = json!(format!(
                "{} Output dependencies use the canonical numerical IR and exact retained-callee facts. Every new definition and physical constant must reach the entry result, which must possibly depend on raw tokens or current hidden. Calls substitute only output-used numeric formals; scans always include the initial state and include items only when the cell uses them. Plans and prospective operands reserve rows for missing output obligations. This structural condition does not prove semantic nonconstancy, usefulness or completion.",
                schema["description"].as_str().unwrap()
            ));
        }
        if version >= 13 {
            schema["description"] = json!(format!(
                "{} Prefix plans also reserve rows to connect separate required dependency groups in the existing value frontier. Intrinsic callee facts form producer groups; only output-used Call arguments and the canonical Scan initial/item dependencies can join them. Mandatory producers contribute their own connection capacity. This optimistic lower bound preserves final shape and output admission without guaranteeing constructibility or usefulness.",
                schema["description"].as_str().unwrap()
            ));
        }
        if (14..=43).contains(&version) {
            schema["description"] = json!(format!(
                "{} Entry plans and prospective choices must also admit a joint typed structural completion within the remaining rows. Search states retain canonical shape pairs, output dependencies and numeric-argument reads; every searched transition uses the same acquired-body admission as a model-authored operation. The search supplies no source or operands and does not prove token-budget completion, semantic nonconstancy or usefulness.",
                schema["description"].as_str().unwrap()
            ));
        }
        if version >= 15 {
            schema["description"] = json!(format!(
                "{} Before the entry parameter table closes, every new physical parameter absent from required callee outputs must be declared in that table. The same output-dependency owner determines these direct-read obligations for operation plans. Shared aliases retain their original shapes and count once; the mask does not insert declarations or operations. This necessary coverage check does not guarantee a typed or token-budget completion.",
                schema["description"].as_str().unwrap()
            ));
        }
        if version >= 16 {
            schema["description"] = json!(format!(
                "{} Entry parameter declarations cover missing required physical aliases before optional new parameters. While any remain, each parameter-name prefix must match the canonical JSON spelling of an outstanding alias from the same native dependency owner. The model chooses alias order and emits every declaration token; existing alias shape, uniqueness and scalar checks still apply. Helper declarations and operation choices are unchanged. No declaration or graph is inserted, and token-budget completion or usefulness is not guaranteed.",
                schema["description"].as_str().unwrap()
            ));
        }
        if (17..22).contains(&version) {
            schema["description"] = json!(format!(
                "{} Unfinished source operation_count decimals for helpers and entry must extend to a count admitted by the same planned-output and single-operation predicates within the remaining shared node allowance. The native owner checks source decimal prefixes before projecting count n to output n-1 at its delimiter. No count, operation or operand is inserted, and this structural domain does not prove token-budget completion or usefulness.",
                schema["description"].as_str().unwrap()
            ));
        }
        if (20..25).contains(&version) {
            schema["description"] = json!(format!(
                "{} From the opening of a retained symbol wrapper, its captured-name domain must intersect canonical typed callee or physical alias admission. This check includes unfinished tags and names, reuses the same canonical visitors and selects no name or operation.",
                schema["description"].as_str().unwrap()
            ));
        }
        if version == 21 {
            schema["description"] = json!(format!(
                "{} The caller supplies the positive remaining original-ID allowance including the next choice and a separate paid EOS. After each hypothetical spelling the shared rows reader bounds its mandatory suffix by ordered structural subsequence coverage using the supplied byte-token alphabet. Pending rows/counts, future entry syntax and outstanding direct physical declarations use the existing typed owners. Variable contents and operands are relaxed; this necessary lower bound supplies no graph and does not guarantee completed acquisition or usefulness.",
                schema["description"].as_str().unwrap()
            ));
        }
        if (22..25).contains(&version) {
            schema["description"] = json!(format!(
                "{} Open-body tag and operand prefixes retain a typed structural continuation within the cumulative row allowance. That allowance is not a chosen output. Closing the nonempty body chooses its actual last row, which must satisfy both context lengths, causality and output dependencies. The caller supplies remaining original IDs including the next choice and a paid EOS. Ordered structural suffix coverage uses the supplied spellings and reserves known producer obligations without fixing future helper placement. It is a necessary relaxation, not a whole-grammar witness, a completion guarantee or evidence of usefulness.",
                schema["description"].as_str().unwrap()
            ));
        }
        if (23..25).contains(&version) {
            schema["description"] = json!(format!(
                "{} The open body's prospective row allowance also intersects the maximum current-body count whose shared ordered suffix projection fits the remaining original IDs and paid EOS. The same typed owner applies this capacity before partial tags and operands, including after parsed-prefix restoration. This inverse structural bound selects no count or graph and remains a necessary relaxation rather than a token-fit witness.",
                schema["description"].as_str().unwrap()
            ));
        }
        if (41..=43).contains(&version) {
            schema["description"] = json!(format!(
                "{} Bodies contain weights then return, with no preselected operation_count. The model selects and closes its own expression; the existing numerical-expressions-v5 codec derives the canonical output from actual postorder operations. The source-root owner remains definition-local. Canonical partial inference retains closed physical Linear matrix domains, and continuation uses necessary producer, dependency-frontier, row and shape bounds without hypothetical future graphs. Global source and lowered-operation caps, original-ID/EOS obligations, completed output/dependency/feature admission and captured-native-rejections-v1 remain. No count, operand or graph is supplied. A prefix can still reach a dead end; this mode does not guarantee token fit, completion or usefulness.",
                schema["description"].as_str().unwrap()
            ));
        }
        if (42..=43).contains(&version) {
            schema["description"] = json!(format!(
                "{} Scan parent and callee-prefix domains additionally require an available pure cell whose two input widths are state,item and whose output width equals state. The shared TensorSignature ABI owner also serves concrete Scan inference. Only already closed real signatures constrain this scalar resource; no cell, child, activation or future graph is supplied. Other typing, causality, input/parameter usage, feature and original-ID bounds remain authoritative. Historical prefix modes are unchanged; an admitted prefix may still fail later checks.",
                schema["description"].as_str().unwrap()
            ));
        }
        if version == 43 {
            schema["description"] = json!(format!(
                "{} Partial expression and reference choices also retain a conservative upper bound on output-reaching required helper and physical-parameter identities through every source-selected ancestor. The canonical field catalogue, closed value dependencies, physical aliases and callee output summaries own this bound. Unknown numerical children and used call arguments remain unrestricted; scalar indices and widths cannot introduce identities. All compatible closed weight and callee domains remain possible until selected. The bound can retain impossible continuations and does not prove input dependence, a feature, completion or usefulness. It supplies no value, scalar or graph, and complete canonical admission and historical languages remain unchanged.",
                schema["description"].as_str().unwrap()
            ));
        }
        if version >= 44 {
            schema["description"] = json!(format!(
                "{} Numerical-rows-v8 reuses named weights/ops bodies with model-selected nonempty flat operation rows. Value operands reference preceding completed rows of the same body; the last actual row is the output. It selects context-v3/output-dependencies-v3, canonical value identities and predicate proofs, and possible-finite-nonzero-v1 for the entry. The shared typed owner enforces both context lengths, physical aliases, callee summaries, raw/hidden input flow and required output dependencies. Open bodies use necessary producer, dependency-frontier, row and shape bounds with original-ID row capacity, without searching for or supplying a future graph. Typed selected/future collection obligations use ordered-structural-subsequence-v5, including all mandatory suffix syntax and a separate paid EOS. The same reader, completed decoder and original-source constructor own this mode; no nested expressions, expression-reference obligations, preselected count, rewrite, new opcode or numerical implementation is added. Captured-native-rejections-v1 retains actual refused choices. Historical languages remain literal; necessary prefix bounds do not guarantee completion or usefulness.",
                schema["description"]
                    .as_str()
                    .unwrap()
                    .replace("numerical-rows-v7", "numerical-rows-v8")
            ));
        }
        if version >= 45 {
            schema["description"] = json!(format!(
                "{} An unfinished flat operation tag retains the complete mandatory row tail before its closing quote. The shared tag-prefix and current typed operand domain own each alternative together with its original-ID suffix cost, including collection forms, outer closures and paid EOS. This local check uses only already available operands and never assigns a future row or graph. The independent monotone row-capacity projection and cumulative canonical admission remain unchanged. This stronger necessary bound does not prove token fit, completion or usefulness.",
                schema["description"].as_str().unwrap()
                    .replace("numerical-rows-v8", "numerical-rows-v9")
                    .replace("Numerical-rows-v8", "Numerical-rows-v9")
                    .replace("ordered-structural-subsequence-v5", "ordered-structural-subsequence-v6")
            ));
        }
        if version >= 46 {
            schema["description"] = json!(format!(
                "{} Matmul takes two preceding FP32 values A[M,K] and B[K,N] and produces A times B with shape [M,N], without transposition or broadcasting. Both values retain their dependencies and reverse gradients; Parameter remains the explicit physical-storage read. Fixed column widths and inference at one and maximum context retain the causal row boundary. Linear keeps its output-by-input physical weight ABI. The same necessary-continuations and open-row owner applies, without the historical exact-completion search. The packet binds its canonical schema resource by SHA256. This capability does not guarantee completion or useful features.",
                schema["description"].as_str().unwrap()
                    .replace("numerical-rows-v9", "numerical-rows-v10")
                    .replace("Numerical-rows-v9", "Numerical-rows-v10")
                    .replace("new opcode or numerical implementation", "alternative numerical implementation")
            ));
        }
        if version == 47 {
            schema["description"] = json!(concat!(
                "Compact numerical-rows-v11 acquisition. Root fields are intent,helpers,entry. ",
                "Intent contains 1..256 descriptive Unicode scalar values. Helpers precede callers and use [local_name,signature,body]; entry is last and its name/signature come from context. ",
                "Signatures use [kind,input_width_or_widths,output_width]. Each body has ordered weights,ops keys; ops contains nonempty model-authored flat operation rows with canonical tags and operand order. ",
                "Weights declare/check physical FP32 storage with [symbol,shape], or reference existing storage with [symbol]. Local names expand in captured namespaces; retained symbols use [\"retained\",full_name]. Required physical aliases precede optional entry declarations. ",
                "For each body, a is TensorSignature::arguments(1).len(), excluding the separate raw-token boundary. Causal has one numerical formal H[T,input_width]; Pure has one [1,width] formal per input_widths entry. ",
                "Values 0..a-1 are these supplied numerical formals. Source row i produces value a+i and can reference formals or preceding source rows only. For R>0 authored rows the output is a+R-1; empty ops is invalid. ",
                "The sole reader emits canonical Argument(0)..Argument(a-1) once before authored rows, through the ordinary typed visitor. Explicit authored Argument rows remain available and count as authored rows. No weights, projection or output graph are supplied. ",
                "Across all new definitions, authored rows sum(R)<=64 and canonical body nodes sum(a+R)<=64, including unused formal bindings. Each helper leaves the later entry's bindings and at least one authored row within this cap. Original and projected source each fit 1MiB, and new physical scalars total at most 65536; aliases count once. ",
                "Original-ID suffix costs and paid EOS cover actual source rows and bytes only, never the implicit bindings. Row capacity translates between authored R and canonical a+R. Open tags retain every mandatory row field and collection tail through ordered-structural-subsequence-v6. ",
                "Canonical inference at one and maximum context length owns shapes, references and causality. Gather indices also accept count,modulus,start,step, expanding indices[j]=(start+j*step)%modulus within the actual input width. ",
                "Matmul accepts FP32 A[M,K],B[K,N] and yields [M,N] without transposition or broadcasting, retaining both dependencies and gradients. Parameter is an explicit storage read; Linear retains its physical [out,in] weight ABI. ",
                "Context-v3/output-dependencies-v3 and possible-finite-nonzero-v1 remain authoritative: every new definition and constant must reach the entry output, which must possibly depend on raw tokens OR a numerical input. Available formals alone prove no output use. Calls substitute only output-used formals; conservative hidden-independent Scan checks remain. ",
                "Necessary producer, dependency-frontier and shape bounds use available values without hypothetical graph search. The completion_state record retains version1 and its seven fields: last_value and compatible_outputs include canonical bindings, while entry_completed requires authored rows and complete admission. Captured-native-rejections-v1 and the five packet keys are unchanged; canonical_schema_sha256 binds the same canonical IR resource. ",
                "Historical languages and source encodings remain literal. Prefix admission does not guarantee completion, useful features or scientific acceptance."
            ));
        }
        if version >= 48 {
            schema["description"] = json!(concat!(
                "Compact numerical-rows-v12 acquisition. Root fields are intent,helpers,entry. ",
                "Intent contains 1..256 descriptive Unicode scalar values. Helpers precede callers and use [local_name,signature,body]; entry is last and its name/signature come from context. ",
                "Signatures use [kind,input_width_or_widths,output_width]. Each body has ordered weights,ops keys; ops contains nonempty model-authored flat operation rows with canonical tags and operand order. ",
                "Weights declare/check physical FP32 storage with [symbol,shape], or reference existing storage with [symbol]. Local names expand in captured namespaces; retained symbols use [\"retained\",full_name]. Required physical aliases precede optional entry declarations. ",
                "For each body, a is TensorSignature::arguments(1).len(), excluding the separate raw-token boundary, and p is its actual canonical parameter table length. Causal has one numerical formal H[T,input_width]; Pure has one [1,width] formal per input_widths entry. ",
                "Values 0..a-1 are supplied numerical formals; values a..a+p-1 read weights 0..p-1 in table order. A vector [n] has value shape [1,n], and a matrix [m,n] keeps [m,n]. Source row i produces value a+p+i and can reference only bindings or preceding rows. For R>0 authored rows the output is a+p+R-1; empty ops is invalid. ",
                "The sole reader emits canonical Argument(0)..Argument(a-1), then Parameter(0)..Parameter(p-1), once through the ordinary typed visitor before authored rows. Explicit authored Argument and Parameter remain available and count as source rows. Storage declarations, shapes, orientation, operations and graph remain model-authored. ",
                "Across all new definitions, authored rows sum(R)<=64 and canonical body nodes sum(a+p+R)<=64, including unused bindings. Each helper reserves the later entry's formals and at least one authored row; its still-unknown parameter count is not guessed. Once a table closes, its actual bindings and a nonempty source body must fit. Original and projected source each fit 1MiB, and new physical scalars total at most 65536. Physical aliases count once for scalars but have a binding node in every body that declares or references them. ",
                "Original-ID suffix costs and paid EOS cover actual source bytes and rows only, never implicit bindings. Row capacity translates between authored R and canonical a+p+R. Bound parameters need no extra authored read row; required physical declarations and calls still retain their source costs. Open tags retain every mandatory row field and collection tail through ordered-structural-subsequence-v6. ",
                "Canonical inference at one and maximum context length owns shapes, references and causality. Gather indices also accept count,modulus,start,step, expanding indices[j]=(start+j*step)%modulus within the actual input width. ",
                "Matmul accepts FP32 A[M,K],B[K,N] and yields [M,N] without transposition or broadcasting, retaining both dependencies and gradients. Linear retains its physical [out,in] weight ABI. ",
                "Context-v3/output-dependencies-v3 and possible-finite-nonzero-v1 remain authoritative: every new definition and constant must reach the entry output, which must possibly depend on raw tokens OR a numerical input. Available bindings prove no output use. Calls substitute only output-used formals; conservative hidden-independent Scan checks remain. ",
                "Necessary producer, dependency-frontier and shape bounds use available values without hypothetical graph search. Completion_state retains version1 and its seven fields: last_value and compatible_outputs include canonical bindings; unread_constants counts reads, not output use; entry_completed requires authored rows and complete admission. Captured-native-rejections-v1 and the five packet keys are unchanged; canonical_schema_sha256 binds the same canonical IR resource. ",
                "Historical languages and source encodings remain literal. Prefix admission does not guarantee completion, useful features or scientific acceptance."
            ));
        }
        if version == 49 {
            schema["description"] = json!(format!(
                "{} This source contract limits only newly acquired definitions; retained functions, canonical IR and historical source limits remain unchanged.",
                schema["description"].as_str().unwrap()
                    .replace(PARAMETER_VALUE_ENCODING, BOUNDED_NODE_ENCODING)
                    .replace("<=64", &format!("<={nodes}"))
            ));
        }
        // Keep ordering local to this language. Enabling preserve_order for
        // serde_json workspace-wide would change unrelated durable contracts.
        #[derive(Serialize)]
        struct Packet<'a> {
            id: &'a str,
            context: &'a Value,
            schema: OrderedSchema<'a>,
            #[serde(skip_serializing_if = "Option::is_none")]
            token_cost_contract: Option<&'static str>,
            #[serde(skip_serializing_if = "Option::is_none")]
            canonical_schema_sha256: Option<String>,
        }
        return serde_json::to_string(&Packet {
            id: match version {
                49 => BOUNDED_NODE_LANGUAGE,
                48 => PARAMETER_VALUE_LANGUAGE,
                47 => FORMAL_INPUT_LANGUAGE,
                46 => MATRIX_PRODUCT_LANGUAGE,
                45 => OPEN_ROW_LANGUAGE,
                44 => FEATURE_ROWS_LANGUAGE,
                43 => PARTIAL_DEPENDENCY_LANGUAGE,
                42 => SCAN_SIGNATURE_LANGUAGE,
                41 => SELF_DELIMITED_FEEDBACK_LANGUAGE,
                40 => REJECTION_FEEDBACK_LANGUAGE,
                39 => NECESSARY_CONTINUATION_LANGUAGE,
                38 => SOURCE_ROOT_OWNER_LANGUAGE,
                37 => SCALAR_RESOURCE_LANGUAGE,
                36 => COUNTED_EXPRESSION_LANGUAGE,
                35 => FINITE_FEATURE_LANGUAGE,
                34 => PREDICATE_DEPENDENCY_LANGUAGE,
                33 => COLLECTION_CHOICE_LANGUAGE,
                32 => TYPED_COLLECTION_LANGUAGE,
                31 => VALUE_DEPENDENCY_LANGUAGE,
                30 => EXPRESSION_REFERENCE_LANGUAGE,
                29 => EXPRESSION_NODE_LANGUAGE,
                28 => PARTIAL_EXPRESSION_LANGUAGE,
                27 => EXPRESSION_ANCESTOR_LANGUAGE,
                26 => EXPRESSION_PREREQUISITE_LANGUAGE,
                25 => EXPRESSION_LANGUAGE,
                24 => NAMED_BODY_LANGUAGE,
                23 => TOKEN_ROW_CAPACITY_LANGUAGE,
                22 => SELF_DELIMITED_LANGUAGE,
                21 => TOKEN_BUDGET_LANGUAGE,
                20 => RETAINED_REFERENCE_LANGUAGE,
                19 => COMPACT_METADATA_LANGUAGE,
                18 => COMPACT_INDICES_LANGUAGE,
                17 => COUNT_PREFIX_LANGUAGE,
                16 => REQUIRED_PARAMETER_LANGUAGE,
                15 => ENTRY_PARAMETER_LANGUAGE,
                14 => TYPED_COMPLETION_LANGUAGE,
                13 => FRONTIER_COMPLETION_LANGUAGE,
                12 => OUTPUT_DEPENDENCY_LANGUAGE,
                11 => ENTRY_BUDGET_LANGUAGE,
                10 => INTENT_LANGUAGE,
                9 => CANONICAL_ENTRY_LANGUAGE,
                8 => CONTEXT_ENTRY_ROWS_LANGUAGE,
                7 => NUMERICAL_ROWS_LANGUAGE,
                6 => SINGLE_OPERATION_LANGUAGE,
                5 => PLANNED_LANGUAGE,
                4 => TYPED_LANGUAGE,
                3 => OPERAND_LANGUAGE,
                _ => ORDERED_LANGUAGE,
            },
            context: &context,
            schema: OrderedSchema(&schema),
            token_cost_contract: if version >= 45 {
                Some(rows::budget::OPEN_ROW_CONTRACT)
            } else if version >= 33 {
                Some(rows::budget::COLLECTION_CHOICE_CONTRACT)
            } else if version >= 32 {
                Some(rows::budget::COLLECTION_CONTRACT)
            } else if version >= 30 {
                Some(rows::budget::REFERENCE_CONTRACT)
            } else if version >= 25 {
                Some(rows::budget::EXPRESSION_CONTRACT)
            } else {
                (version >= 21).then_some(rows::budget::CONTRACT)
            },
            canonical_schema_sha256: (version >= 46).then(|| sha256_hex(WIRE.as_bytes())),
        })
        .map_err(value_error);
    }
    serde_json::to_string(&json!({"id": LANGUAGE, "context": context, "schema": schema}))
        .map_err(value_error)
}

/// The canonical schema's required lists already specify its dependency order.
/// Preserve that order in properties while recursively specializing the schema.
struct OrderedSchema<'a>(&'a Value);

impl Serialize for OrderedSchema<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            Value::Object(object) => {
                let mut map = serializer.serialize_map(Some(object.len()))?;
                for (key, value) in object {
                    if key == "properties" {
                        map.serialize_entry(
                            key,
                            &Properties {
                                values: value.as_object().unwrap(),
                                required: object.get("required").and_then(Value::as_array),
                            },
                        )?;
                    } else {
                        map.serialize_entry(key, &OrderedSchema(value))?;
                    }
                }
                map.end()
            }
            Value::Array(values) => {
                let mut sequence = serializer.serialize_seq(Some(values.len()))?;
                for value in values {
                    sequence.serialize_element(&OrderedSchema(value))?;
                }
                sequence.end()
            }
            value => value.serialize(serializer),
        }
    }
}

struct Properties<'a> {
    values: &'a serde_json::Map<String, Value>,
    required: Option<&'a Vec<Value>>,
}

impl Serialize for Properties<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.values.len()))?;
        let required = self.required.map_or(&[][..], Vec::as_slice);
        for name in required.iter().filter_map(Value::as_str) {
            if let Some(value) = self.values.get(name) {
                map.serialize_entry(name, &OrderedSchema(value))?;
            }
        }
        for (name, value) in self.values {
            if !required.iter().any(|value| value.as_str() == Some(name)) {
                map.serialize_entry(name, &OrderedSchema(value))?;
            }
        }
        map.end()
    }
}

fn value_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn raw_alphabet(tokens: &[u32], vocabulary: usize) -> PyResult<BTreeSet<u32>> {
    let unique: BTreeSet<_> = tokens.iter().copied().collect();
    if tokens.is_empty()
        || tokens.len() != unique.len()
        || tokens.iter().any(|&token| token as usize >= vocabulary)
    {
        return Err(value_error(
            "raw-token alphabet must be nonempty, unique and inside the vocabulary",
        ));
    }
    Ok(unique)
}

fn grammar_token_ids(mask: &[u8], vocabulary_size: usize) -> impl Iterator<Item = usize> + '_ {
    let (words, _) = mask.as_chunks::<4>();
    words
        .iter()
        .enumerate()
        .flat_map(|(word_index, &bytes)| {
            let mut bits = u32::from_le_bytes(bytes);
            std::iter::from_fn(move || {
                if bits == 0 {
                    return None;
                }
                let offset = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                Some(word_index * 32 + offset)
            })
        })
        .take_while(move |&id| id < vocabulary_size)
}

/// Keep only observed failures, in the filter's ascending original-token order.
/// Samples are bounded; neither a representative nor its text repairs the source.
fn record_rejection(
    samples: &mut Vec<Value>,
    token_id: usize,
    phase: &str,
    error: impl std::fmt::Display,
) {
    const MAX_SAMPLES: usize = 4;
    const MAX_ERROR_SCALARS: usize = 256;
    if samples.len() == MAX_SAMPLES {
        return;
    }
    let error = error.to_string();
    let mut characters = error.chars();
    let message: String = characters.by_ref().take(MAX_ERROR_SCALARS).collect();
    let truncated = characters.next().is_some();
    samples.push(json!({
        "token_id": token_id,
        "phase": phase,
        "error": message,
        "error_truncated": truncated,
    }));
}

/// Byte spellings are supplied by the pinned tokenizer, once per language.
/// This is a prefix resource owner, not a second numerical compiler.
#[pyclass(name = "NativeAcquisitionMask", module = "pyxlog._native")]
pub(crate) struct PyNativeAcquisitionMask {
    token_bytes: Vec<Vec<u8>>,
    retained: BTreeSet<String>,
    ordered: bool,
    planned_output: bool,
    check_single_operation: bool,
    raw_tokens: BTreeSet<u32>,
    operation_fields: Option<BTreeMap<String, Vec<String>>>,
    typed_context: Option<Value>,
    numerical_rows: bool,
    formal_inputs: bool,
    bound_parameters: bool,
    context_entry_rows: bool,
    canonical_entry_formals: bool,
    has_intent: bool,
    entry_budget: bool,
    output_dependencies: bool,
    feature_output: bool,
    counted_expressions: bool,
    scalar_resource_domains: bool,
    source_root_ownership: bool,
    necessary_continuations: bool,
    scan_signature_domains: bool,
    partial_dependency_domains: bool,
    rejection_language_sha256: Option<String>,
    frontier_completion: bool,
    entry_parameter_coverage: bool,
    required_parameter_names: bool,
    operation_count_prefix: bool,
    compact_indices: bool,
    compact_metadata: bool,
    retained_reference_prefix: bool,
    self_delimited: bool,
    named_body: bool,
    expressions: bool,
    parent_prerequisites: bool,
    ancestor_typing: bool,
    partial_expressions: bool,
    expression_node_obligations: bool,
    value_references: bool,
    typed_collections: bool,
    collection_choices: bool,
    open_row_suffix: bool,
    token_row_capacity: bool,
    token_budget: Option<rows::budget::Alphabet>,
    completion_cache: Option<Arc<typed::CompletionCache>>,
    parsed_prefix: Option<Mutex<Option<ParsedOperations>>>,
}

struct CanonicalPrefix<'a> {
    bytes: Cow<'a, [u8]>,
    operation_count: Option<&'a [u8]>,
    indices: Vec<rows::indices::Record>,
    pending_indices: Option<rows::indices::Pending<'a>>,
    pending_retained: Option<rows::metadata::PendingReference>,
    expression_parents: Vec<rows::expressions::Parent>,
    expression_operation: usize,
    expression_nodes: rows::expressions::Nodes,
    expression_reference: Option<rows::expressions::Reference<'a>>,
    budget: rows::budget::State,
}

#[pymethods]
impl PyNativeAcquisitionMask {
    #[new]
    fn new(language_json: &str, token_bytes: Vec<Vec<u8>>) -> PyResult<Self> {
        let language: Value = serde_json::from_str(language_json).map_err(value_error)?;
        let context = &language["context"];
        let bounded_nodes = language["id"] == BOUNDED_NODE_LANGUAGE;
        let bound_parameters = language["id"] == PARAMETER_VALUE_LANGUAGE || bounded_nodes;
        let formal_inputs = language["id"] == FORMAL_INPUT_LANGUAGE || bound_parameters;
        let matrix_product = language["id"] == MATRIX_PRODUCT_LANGUAGE || formal_inputs;
        let open_row_suffix = language["id"] == OPEN_ROW_LANGUAGE || matrix_product;
        let feature_rows = language["id"] == FEATURE_ROWS_LANGUAGE || open_row_suffix;
        let partial_dependency_domains = language["id"] == PARTIAL_DEPENDENCY_LANGUAGE;
        let self_delimited_feedback = language["id"] == SELF_DELIMITED_FEEDBACK_LANGUAGE
            || language["id"] == SCAN_SIGNATURE_LANGUAGE
            || partial_dependency_domains;
        let scan_signature_domains =
            language["id"] == SCAN_SIGNATURE_LANGUAGE || partial_dependency_domains || feature_rows;
        let rejection_language_sha256 = (language["id"] == REJECTION_FEEDBACK_LANGUAGE
            || self_delimited_feedback
            || feature_rows)
            .then(|| sha256_hex(language_json.as_bytes()));
        let necessary_continuations = language["id"] == NECESSARY_CONTINUATION_LANGUAGE
            || rejection_language_sha256.is_some();
        let source_root_ownership =
            language["id"] == SOURCE_ROOT_OWNER_LANGUAGE || necessary_continuations;
        let scalar_resource_domains =
            language["id"] == SCALAR_RESOURCE_LANGUAGE || source_root_ownership;
        let counted_expressions = !self_delimited_feedback
            && !feature_rows
            && (language["id"] == COUNTED_EXPRESSION_LANGUAGE || scalar_resource_domains);
        let feature_output = language["id"] == FINITE_FEATURE_LANGUAGE
            || counted_expressions
            || self_delimited_feedback
            || feature_rows;
        let predicate_values = language["id"] == PREDICATE_DEPENDENCY_LANGUAGE || feature_output;
        let collection_choices = language["id"] == COLLECTION_CHOICE_LANGUAGE || predicate_values;
        let typed_collections = language["id"] == TYPED_COLLECTION_LANGUAGE || collection_choices;
        let value_identities = language["id"] == VALUE_DEPENDENCY_LANGUAGE || typed_collections;
        let value_references =
            !feature_rows && (language["id"] == EXPRESSION_REFERENCE_LANGUAGE || value_identities);
        let expression_node_obligations =
            language["id"] == EXPRESSION_NODE_LANGUAGE || value_references;
        let partial_expressions =
            language["id"] == PARTIAL_EXPRESSION_LANGUAGE || expression_node_obligations;
        let ancestor_typing = language["id"] == EXPRESSION_ANCESTOR_LANGUAGE || partial_expressions;
        let parent_prerequisites =
            language["id"] == EXPRESSION_PREREQUISITE_LANGUAGE || ancestor_typing;
        let expressions = language["id"] == EXPRESSION_LANGUAGE || parent_prerequisites;
        if (expressions || feature_rows)
            && language.as_object().is_none_or(|packet| {
                packet.len() != if matrix_product { 5 } else { 4 }
                    || ["id", "context", "schema", "token_cost_contract"]
                        .iter()
                        .any(|key| !packet.contains_key(*key))
            })
        {
            return Err(value_error(
                "native acquisition language packet fields differ",
            ));
        }
        if matrix_product && language["canonical_schema_sha256"] != sha256_hex(WIRE.as_bytes()) {
            return Err(value_error("native canonical schema identity differs"));
        }
        let named_body = language["id"] == NAMED_BODY_LANGUAGE || expressions || feature_rows;
        let token_row_capacity = language["id"] == TOKEN_ROW_CAPACITY_LANGUAGE
            || language["id"] == NAMED_BODY_LANGUAGE
            || feature_rows;
        let self_delimited =
            language["id"] == SELF_DELIMITED_LANGUAGE || token_row_capacity || expressions;
        let token_budget = language["id"] == TOKEN_BUDGET_LANGUAGE || self_delimited;
        let cost_contract = if open_row_suffix {
            rows::budget::OPEN_ROW_CONTRACT
        } else if collection_choices {
            rows::budget::COLLECTION_CHOICE_CONTRACT
        } else if typed_collections {
            rows::budget::COLLECTION_CONTRACT
        } else if value_references {
            rows::budget::REFERENCE_CONTRACT
        } else if expressions {
            rows::budget::EXPRESSION_CONTRACT
        } else {
            rows::budget::CONTRACT
        };
        if token_budget && language["token_cost_contract"] != cost_contract {
            return Err(value_error("native original-token cost contract differs"));
        }
        let retained_reference_prefix =
            language["id"] == RETAINED_REFERENCE_LANGUAGE || token_budget;
        let compact_metadata =
            language["id"] == COMPACT_METADATA_LANGUAGE || retained_reference_prefix;
        let compact_indices = language["id"] == COMPACT_INDICES_LANGUAGE || compact_metadata;
        let count_features = language["id"] == COUNT_PREFIX_LANGUAGE || compact_indices;
        let operation_count_prefix = counted_expressions || (count_features && !self_delimited);
        let required_parameter_names =
            language["id"] == REQUIRED_PARAMETER_LANGUAGE || count_features;
        let entry_parameter_coverage =
            language["id"] == ENTRY_PARAMETER_LANGUAGE || required_parameter_names;
        let completion_cache = (language["id"] == TYPED_COMPLETION_LANGUAGE
            || entry_parameter_coverage)
            .then(|| Arc::new(typed::CompletionCache::default()));
        let frontier_completion =
            language["id"] == FRONTIER_COMPLETION_LANGUAGE || completion_cache.is_some();
        let output_dependencies =
            language["id"] == OUTPUT_DEPENDENCY_LANGUAGE || frontier_completion;
        if (language["id"] != LANGUAGE
            && language["id"] != ORDERED_LANGUAGE
            && language["id"] != OPERAND_LANGUAGE
            && language["id"] != TYPED_LANGUAGE
            && language["id"] != PLANNED_LANGUAGE
            && language["id"] != SINGLE_OPERATION_LANGUAGE
            && language["id"] != NUMERICAL_ROWS_LANGUAGE
            && language["id"] != CONTEXT_ENTRY_ROWS_LANGUAGE
            && language["id"] != CANONICAL_ENTRY_LANGUAGE
            && language["id"] != INTENT_LANGUAGE
            && language["id"] != ENTRY_BUDGET_LANGUAGE
            && !output_dependencies)
            || context["version"]
                != if value_identities {
                    3
                } else if output_dependencies {
                    2
                } else {
                    1
                }
            || (output_dependencies
                && context["dependency_contract"]
                    != if predicate_values {
                        "output-dependencies-v3"
                    } else if value_identities {
                        "output-dependencies-v2"
                    } else {
                        "output-dependencies-v1"
                    })
            || context["limits"]
                != json!({"source_bytes": ACQUIRED_SOURCE_BYTES,
                "nodes": if bounded_nodes { BOUNDED_ACQUISITION_NODES } else { ACQUIRED_NODES },
                "new_scalars": ACQUIRED_SCALARS, "output_width": ACQUIRED_WIDTH})
            || context["vocabulary"].as_u64() != Some(token_bytes.len() as u64)
        {
            return Err(value_error("native acquisition language contract differs"));
        }
        if feature_output && context["entry_output_contract"] != FEATURE_OUTPUT_CONTRACT {
            return Err(value_error("native entry feature contract differs"));
        }
        let parameters: Vec<TensorParameter> =
            serde_json::from_value(context["parameters"].clone()).map_err(value_error)?;
        if parameters.iter().any(|parameter| !parameter.float32) {
            return Err(value_error("retained acquisition parameters must be FP32"));
        }
        let ordered = language["id"] != LANGUAGE;
        let entry_budget = language["id"] == ENTRY_BUDGET_LANGUAGE || output_dependencies;
        let has_intent = language["id"] == INTENT_LANGUAGE || entry_budget;
        let canonical_entry_formals = language["id"] == CANONICAL_ENTRY_LANGUAGE || has_intent;
        let context_entry_rows =
            language["id"] == CONTEXT_ENTRY_ROWS_LANGUAGE || canonical_entry_formals;
        let numerical_rows = language["id"] == NUMERICAL_ROWS_LANGUAGE || context_entry_rows;
        let check_single_operation = language["id"] == SINGLE_OPERATION_LANGUAGE || numerical_rows;
        let planned_output = counted_expressions
            || (!self_delimited && (language["id"] == PLANNED_LANGUAGE || check_single_operation));
        let typed = language["id"] == TYPED_LANGUAGE || planned_output || self_delimited;
        let raw_tokens = if ordered {
            let tokens = serde_json::from_value::<Vec<u32>>(context["raw_token_ids"].clone())
                .map_err(value_error)?;
            raw_alphabet(&tokens, token_bytes.len())?
        } else {
            BTreeSet::new()
        };
        // Required operand fields come from the same wire schema as the
        // compiler-facing packet, never from an authored operation sequence.
        let operation_fields = if language["id"] == OPERAND_LANGUAGE || typed {
            Some(operation_fields(matrix_product)?)
        } else {
            None
        };
        if typed {
            let max_context = context["max_context"]
                .as_u64()
                .filter(|&value| value > 0)
                .ok_or_else(|| value_error("typed acquisition requires a positive context bound"))?
                as usize;
            if token_bytes.is_empty()
                || context["entrypoint"].as_str().is_none_or(str::is_empty)
                || (compact_metadata
                    && ["function_prefix", "parameter_prefix"]
                        .iter()
                        .any(|key| context[*key].as_str().is_none_or(str::is_empty)))
                || !context["params"].is_array()
                || !context["return_type"].is_object()
            {
                return Err(value_error("typed acquisition ABI is incomplete"));
            }
            let callees = context["callees"]
                .as_object()
                .ok_or_else(|| value_error("typed acquisition requires known callee signatures"))?;
            for (name, callee) in callees {
                let signature: TensorSignature =
                    serde_json::from_value(callee["signature"].clone()).map_err(value_error)?;
                signature.arguments(max_context).map_err(value_error)?;
                signature
                    .output(max_context, token_bytes.len())
                    .map_err(value_error)?;
                if output_dependencies {
                    let record = &callee["output_dependencies"];
                    if record.as_object().is_none_or(|record| {
                        record.len() != if value_identities { 5 } else { 4 }
                            || ["arguments", "tokens", "definitions", "parameters"]
                                .iter()
                                .any(|key| !record.contains_key(*key))
                            || (value_identities && !record.contains_key("value_identity"))
                    }) {
                        return Err(value_error("retained output dependency fields differ"));
                    }
                    let dependencies: TensorOutputDependencies =
                        serde_json::from_value(callee["output_dependencies"].clone())
                            .map_err(value_error)?;
                    let arguments = signature.arguments(1).map_err(value_error)?.len();
                    let identity_valid = match &dependencies.value_identity {
                        None => !value_identities,
                        Some(TensorValueIdentity::Unknown) => value_identities,
                        Some(TensorValueIdentity::Zero) => {
                            value_identities
                                && !dependencies.has_input()
                                && dependencies.parameters.is_empty()
                        }
                        Some(TensorValueIdentity::Argument(argument)) => {
                            value_identities
                                && *argument < arguments
                                && dependencies.arguments == BTreeSet::from([*argument])
                                && !dependencies.tokens
                                && dependencies.parameters.is_empty()
                        }
                        Some(TensorValueIdentity::Operation(_)) => false,
                    };
                    if !identity_valid
                        || dependencies
                            .arguments
                            .iter()
                            .any(|&argument| argument >= arguments)
                        || !dependencies.definitions.contains(name)
                        || dependencies
                            .definitions
                            .iter()
                            .any(|name| !callees.contains_key(name))
                        || dependencies
                            .parameters
                            .iter()
                            .any(|name| !parameters.iter().any(|parameter| &parameter.name == name))
                        || (matches!(signature, TensorSignature::Pure { .. })
                            && dependencies.tokens)
                    {
                        return Err(value_error(
                            "retained output dependencies differ from the ABI",
                        ));
                    }
                }
            }
        }
        Ok(Self {
            numerical_rows,
            formal_inputs,
            bound_parameters,
            context_entry_rows,
            canonical_entry_formals,
            has_intent,
            entry_budget,
            output_dependencies,
            feature_output,
            counted_expressions,
            scalar_resource_domains,
            source_root_ownership,
            necessary_continuations,
            scan_signature_domains,
            partial_dependency_domains,
            rejection_language_sha256,
            frontier_completion,
            entry_parameter_coverage,
            required_parameter_names,
            operation_count_prefix,
            compact_indices,
            compact_metadata,
            retained_reference_prefix,
            self_delimited,
            named_body,
            expressions,
            parent_prerequisites,
            ancestor_typing,
            partial_expressions,
            expression_node_obligations,
            value_references,
            typed_collections,
            collection_choices,
            open_row_suffix,
            token_row_capacity,
            token_budget: token_budget.then(|| rows::budget::Alphabet::new(&token_bytes)),
            parsed_prefix: completion_cache.as_ref().map(|_| Mutex::new(None)),
            completion_cache,
            ordered,
            planned_output,
            check_single_operation,
            raw_tokens,
            token_bytes,
            operation_fields,
            typed_context: typed.then(|| context.clone()),
            retained: parameters
                .into_iter()
                .map(|parameter| parameter.name)
                .collect(),
        })
    }

    /// Intersect the grammar's mask with cumulative native resource admission.
    /// Empty spellings represent EOS; the grammar decides when EOS is legal.
    #[pyo3(signature = (prefix, allowed_mask, *, remaining_tokens=None))]
    fn filter(
        &self,
        py: Python<'_>,
        prefix: &[u8],
        allowed_mask: &[u8],
        remaining_tokens: Option<usize>,
    ) -> PyResult<Py<PyBytes>> {
        let (mask, _) = self.filter_inner(py, prefix, allowed_mask, remaining_tokens, false)?;
        Ok(PyBytes::new(py, &mask).unbind())
    }

    /// Capture actual rejected candidates in the same filtering traversal.
    #[pyo3(signature = (prefix, allowed_mask, *, remaining_tokens))]
    fn filter_with_rejections(
        &self,
        py: Python<'_>,
        prefix: &[u8],
        allowed_mask: &[u8],
        remaining_tokens: usize,
    ) -> PyResult<(Py<PyBytes>, Option<String>)> {
        if self.rejection_language_sha256.is_none() {
            return Err(value_error(
                "rejection capture requires acquisition language version 40 through 45",
            ));
        }
        let (mask, report) =
            self.filter_inner(py, prefix, allowed_mask, Some(remaining_tokens), true)?;
        Ok((PyBytes::new(py, &mask).unbind(), report))
    }

    /// Describe completed prefix state without selecting tokens or changing it.
    fn completion_state(&self, prefix: &[u8]) -> PyResult<String> {
        if self.typed_context.is_none() {
            return Err(value_error(
                "completion state requires acquisition language version 4",
            ));
        }
        let canonical = self.canonical_prefix(prefix).map_err(value_error)?;
        let resources = self
            .resources(&canonical, None, false, None)
            .map_err(value_error)?;
        serde_json::to_string(&resources.completion_state().map_err(value_error)?)
            .map_err(value_error)
    }

    /// Elaborate complete compact source with the packet's captured native ABI.
    fn decode_definition(&self, source_bytes: &[u8]) -> PyResult<String> {
        if !self.numerical_rows {
            return Err(value_error(
                "definition decoding requires numerical rows language",
            ));
        }
        let (entrypoint, definitions) = rows::definitions(
            source_bytes,
            self.typed_context.as_ref().unwrap(),
            self.operation_fields.as_ref().unwrap(),
            self.context_entry_rows,
            self.has_intent,
            self.compact_indices,
            self.compact_metadata,
            self.self_delimited,
            self.named_body,
            self.expressions,
            self.value_references,
            self.feature_output,
            self.counted_expressions,
            self.formal_inputs,
            self.bound_parameters,
        )
        .map_err(value_error)?;
        if self.typed_context.as_ref().unwrap()["version"] == 3 {
            // Complete-source elaboration precedes seeded parameter creation.
            // Reuse the live prefix owner so decode cannot admit a value that
            // the same captured semantic contract rejects during token choice.
            let canonical = self.canonical_prefix(source_bytes).map_err(value_error)?;
            self.resources(&canonical, None, false, None)
                .map_err(value_error)?;
        }
        serde_json::to_string(&json!({"entrypoint": entrypoint, "definitions": definitions}))
            .map_err(value_error)
    }
}

impl PyNativeAcquisitionMask {
    fn filter_inner(
        &self,
        py: Python<'_>,
        prefix: &[u8],
        allowed_mask: &[u8],
        remaining_tokens: Option<usize>,
        capture_rejections: bool,
    ) -> PyResult<(Vec<u8>, Option<String>)> {
        if allowed_mask.len() != self.token_bytes.len().div_ceil(32) * 4 {
            return Err(value_error("acquisition mask vocabulary differs"));
        }
        if self.token_budget.is_some() != remaining_tokens.is_some() || remaining_tokens == Some(0)
        {
            return Err(value_error(if self.self_delimited {
                "positive remaining original IDs are required for this token-budgeted language"
            } else {
                "positive remaining original IDs must be supplied exactly for acquisition language 21"
            }));
        }
        if let Some(cache) = &self.completion_cache {
            cache.clear_search();
        }
        let (mask, samples) = py.detach(|| {
            let mut parsed = self
                .parsed_prefix
                .as_ref()
                .map(|state| state.lock().unwrap());
            let mut checkpoint = parsed.as_mut().and_then(|state| state.take());
            if parsed.is_some() && allowed_mask.iter().any(|byte| *byte != 0) {
                match self.canonical_prefix(prefix) {
                    Ok(canonical) => {
                        if checkpoint
                            .as_ref()
                            .is_some_and(|state| !canonical.bytes.starts_with(&state.bytes))
                        {
                            checkpoint = None;
                        }
                        // Only the actual input may advance the checkpoint.
                        // Hypothetical spellings below always check their tail.
                        let budget =
                            self.token_budget
                                .as_ref()
                                .map(|alphabet| rows::budget::Bound {
                                    alphabet,
                                    state: &canonical.budget,
                                    remaining: remaining_tokens.unwrap(),
                                    eos: false,
                                    typed_collections: self.typed_collections,
                                });
                        let next = self
                            .resources(&canonical, checkpoint.as_ref(), true, budget)
                            .ok()
                            .and_then(|resources| resources.parsed_prefix);
                        if next.is_some() {
                            checkpoint = next;
                        }
                    }
                    Err(_) => checkpoint = None,
                }
            }
            let mut mask = allowed_mask.to_vec();
            let mut samples = Vec::new();
            let mut bytes = prefix.to_vec();
            for id in grammar_token_ids(allowed_mask, self.token_bytes.len()) {
                let spelling = &self.token_bytes[id];
                let bit = 1 << (id % 8);
                bytes.truncate(prefix.len());
                bytes.extend_from_slice(spelling);
                let canonical = match self.canonical_prefix(&bytes) {
                    Ok(canonical) => canonical,
                    Err(error) => {
                        if capture_rejections {
                            record_rejection(&mut samples, id, "canonical_prefix", error);
                        }
                        mask[id / 8] &= !bit;
                        continue;
                    }
                };
                let budget = self
                    .token_budget
                    .as_ref()
                    .map(|alphabet| rows::budget::Bound {
                        alphabet,
                        state: &canonical.budget,
                        remaining: remaining_tokens.unwrap() - 1,
                        eos: spelling.is_empty(),
                        typed_collections: self.typed_collections,
                    });
                if let Err(error) = self.resources(&canonical, checkpoint.as_ref(), false, budget) {
                    if capture_rejections {
                        record_rejection(&mut samples, id, "resources", error);
                    }
                    mask[id / 8] &= !bit;
                }
            }
            if let Some(parsed) = &mut parsed {
                **parsed = checkpoint;
            }
            (mask, samples)
        });
        let report = if capture_rejections && mask.iter().all(|byte| *byte == 0) {
            let candidates: usize = allowed_mask
                .iter()
                .map(|byte| byte.count_ones() as usize)
                .sum();
            Some(
                serde_json::to_string(&json!({
                    "version": 1,
                    "language_sha256": self.rejection_language_sha256.as_ref().unwrap(),
                    "prefix_sha256": sha256_hex(prefix),
                    "grammar_mask_sha256": sha256_hex(allowed_mask),
                    "remaining_tokens": remaining_tokens.unwrap(),
                    "grammar_candidates": candidates,
                    "rejected_candidates": candidates,
                    "omitted_candidates": candidates - samples.len(),
                    "samples": samples,
                }))
                .map_err(value_error)?,
            )
        } else {
            None
        };
        Ok((mask, report))
    }

    fn resources<'a>(
        &'a self,
        prefix: &'a CanonicalPrefix<'_>,
        reusable_prefix: Option<&'a ParsedOperations>,
        capture_prefix: bool,
        token_budget: Option<rows::budget::Bound<'a>>,
    ) -> Result<Resources<'a>, serde_json::Error> {
        let resources = resource_prefix(
            &prefix.bytes,
            &self.retained,
            self.ordered,
            &self.raw_tokens,
            self.operation_fields.as_ref(),
            self.typed_context.as_ref(),
            self.planned_output,
            self.check_single_operation,
            self.canonical_entry_formals,
            self.entry_budget,
            self.output_dependencies,
            self.frontier_completion,
            self.entry_parameter_coverage,
            self.required_parameter_names,
            self.completion_cache.as_ref(),
            reusable_prefix,
            capture_prefix,
            token_budget,
            self.self_delimited,
            self.token_row_capacity,
            self.ancestor_typing.then_some((
                prefix.expression_parents.as_slice(),
                prefix.expression_operation,
            )),
            self.partial_expressions,
            self.expression_node_obligations
                .then_some(prefix.expression_nodes),
            self.value_references,
            self.feature_output,
            self.scalar_resource_domains,
            self.source_root_ownership,
            self.necessary_continuations,
            self.scan_signature_domains,
            self.partial_dependency_domains,
            self.formal_inputs,
            self.bound_parameters,
        )?;
        for parent in &prefix.expression_parents {
            resources.admit_expression_parent(parent)?;
        }
        resources.admit_expression_ancestors()?;
        resources.admit_expression_nodes()?;
        if let Some(reference) = prefix.expression_reference {
            resources.admit_expression_reference(reference)?;
        }
        // These common source obligations cannot be reduced by choosing a
        // count or retained reference. Reject them before exploring either
        // domain; both searches below only check the same parsed facts.
        if !resources.permits_token_budget(None) {
            return Err(serde_json::Error::custom(
                "remaining original IDs cannot cover mandatory source and paid EOS",
            ));
        }
        if resources.self_delimited
            && resources.program.parameters_complete
            && resources.program_definition_index == resources.definition_index
            && resources.program.typed.as_ref().is_some_and(|program| {
                program.row_allowance.is_some_and(|rows| {
                    rows.checked_sub(1)
                        .is_none_or(|output| !program.permits_plan(output, &resources.signatures))
                })
            })
        {
            return Err(serde_json::Error::custom(
                "open body has no typed continuation within the remaining rows",
            ));
        }
        if let Some(count) = prefix.operation_count {
            // Reused operation facts cannot replace admission of this source
            // decimal. Its current definition owns the typed plan and budget.
            resources.permits_operation_count_prefix(count)?;
        }
        // The canonical cache may legitimately reuse an equivalent Gather.
        // Source-only descriptor bounds must still be checked for every input.
        for record in &prefix.indices {
            resources.validate_structured_indices(record)?;
        }
        if let Some(pending) = &prefix.pending_indices {
            if resources.definition_index != Some(pending.target.definition_index)
                || resources.definition_name.as_deref() != Some(pending.target.definition.as_str())
                || resources.program.operations != pending.target.operation
            {
                return Err(serde_json::Error::custom(
                    "structured indices prefix owner differs",
                ));
            }
            rows::indices::admit_prefix(
                pending,
                resources.program.typed.as_ref().unwrap(),
                &resources.signatures,
                resources.bytes.len(),
                self.typed_context.as_ref().unwrap(),
                resources
                    .expression_continuation()
                    .as_ref()
                    .map(|continuation| continuation.borrow(resources.operation_fields.unwrap())),
            )?;
        }
        if let Some(pending) = &prefix.pending_retained {
            let context = self.typed_context.as_ref().unwrap();
            let names = rows::metadata::retained_names(context, pending.function);
            let permitted = names.into_iter().any(|name| {
                let expected = serde_json::to_vec(name).unwrap();
                let tail = &prefix.bytes[pending.value_offset - 1..];
                let matches = if pending.function {
                    operation_prefix(tail, name)
                } else {
                    value_prefix(tail, &expected)
                };
                if !matches
                    || pending
                        .value_offset
                        .checked_add(expected.len())
                        .is_none_or(|size| size > ACQUIRED_SOURCE_BYTES)
                {
                    return false;
                }
                let mut bytes = prefix.bytes[..pending.value_offset].to_vec();
                bytes.extend_from_slice(&expected);
                // Check only this source-selected reference domain through
                // the same canonical visitors. No name is emitted or retained
                // as a choice, and no prospective operation advances a cache.
                let candidate = CanonicalPrefix {
                    bytes: Cow::Owned(bytes),
                    operation_count: None,
                    indices: Vec::new(),
                    pending_indices: None,
                    pending_retained: None,
                    expression_parents: prefix.expression_parents.clone(),
                    expression_operation: prefix.expression_operation,
                    expression_nodes: prefix.expression_nodes,
                    expression_reference: prefix.expression_reference,
                    budget: rows::budget::State::default(),
                };
                // Completing a reference domain spends no original IDs. Keep
                // the actual source state and remainder for linked row capacity.
                self.resources(
                    &candidate,
                    reusable_prefix,
                    false,
                    token_budget.filter(|_| self.token_row_capacity || self.expressions),
                )
                .is_ok()
            });
            if !permitted {
                return Err(serde_json::Error::custom(
                    "retained symbol has no compatible native source continuation",
                ));
            }
        }
        Ok(resources)
    }

    fn canonical_prefix<'a>(&self, source: &'a [u8]) -> Result<CanonicalPrefix<'a>, String> {
        if self.numerical_rows {
            rows::prefix(
                source,
                self.typed_context.as_ref().unwrap(),
                self.operation_fields.as_ref().unwrap(),
                self.context_entry_rows,
                self.has_intent,
                self.compact_indices,
                self.compact_metadata,
                self.self_delimited,
                self.named_body,
                self.expressions,
                self.value_references,
                self.parent_prerequisites,
                self.ancestor_typing,
                self.token_budget.is_some(),
                self.collection_choices,
                self.counted_expressions,
                self.open_row_suffix,
                self.formal_inputs,
                self.bound_parameters,
            )
            .map(|prefix| CanonicalPrefix {
                bytes: Cow::Owned(prefix.bytes),
                operation_count: if self.operation_count_prefix {
                    prefix.operation_count
                } else {
                    None
                },
                indices: prefix.indices,
                pending_indices: prefix.pending_indices,
                pending_retained: if self.retained_reference_prefix {
                    prefix.pending_retained
                } else {
                    None
                },
                expression_parents: prefix.expression_parents,
                expression_operation: prefix.expression_operation,
                expression_nodes: prefix.expression_nodes,
                expression_reference: prefix.expression_reference,
                budget: prefix.budget,
            })
        } else if source.len() > ACQUIRED_SOURCE_BYTES {
            Err("acquisition source byte budget exceeded".into())
        } else {
            Ok(CanonicalPrefix {
                bytes: Cow::Borrowed(source),
                operation_count: None,
                indices: Vec::new(),
                pending_indices: None,
                pending_retained: None,
                expression_parents: Vec::new(),
                expression_operation: 0,
                expression_nodes: rows::expressions::Nodes::default(),
                expression_reference: None,
                budget: rows::budget::State::default(),
            })
        }
    }
}

fn operation_fields(matrix_product: bool) -> PyResult<BTreeMap<String, Vec<String>>> {
    let wire = wire_schema(matrix_product)?;
    Ok(wire["$defs"]["TensorOperation"]["oneOf"]
        .as_array()
        .unwrap()
        .iter()
        .map(|operation| {
            (
                operation["properties"]["operation"]["const"]
                    .as_str()
                    .unwrap()
                    .to_owned(),
                operation["required"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|field| field.as_str().unwrap().to_owned())
                    .collect(),
            )
        })
        .collect())
}

pub(super) fn decode_numerical_rows(
    source: &[u8],
    context: &Value,
    context_entry: bool,
    has_intent: bool,
    compact_indices: bool,
    compact_metadata: bool,
    self_delimited: bool,
    named_body: bool,
    expressions: bool,
    value_references: bool,
    feature_output: bool,
    counted_expressions: bool,
    matrix_product: bool,
    formal_inputs: bool,
    bound_parameters: bool,
) -> PyResult<(String, Vec<FuncDef>)> {
    rows::definitions(
        source,
        context,
        &operation_fields(matrix_product)?,
        context_entry,
        has_intent,
        compact_indices,
        compact_metadata,
        self_delimited,
        named_body,
        expressions,
        value_references,
        feature_output,
        counted_expressions,
        formal_inputs,
        bound_parameters,
    )
    .map_err(value_error)
}

struct Resources<'a> {
    bytes: &'a [u8],
    retained: &'a BTreeSet<String>,
    parameters: BTreeMap<String, usize>,
    scalars: usize,
    nodes: usize,
    node_limit: usize,
    ordered: bool,
    planned_output: bool,
    self_delimited: bool,
    check_single_operation: bool,
    canonical_entry_formals: bool,
    entry_budget: bool,
    output_dependencies: bool,
    feature_output: bool,
    scalar_resource_domains: bool,
    source_root_ownership: bool,
    necessary_continuations: bool,
    scan_signature_domains: bool,
    partial_dependency_domains: bool,
    frontier_completion: bool,
    entry_parameter_coverage: bool,
    required_parameter_names: bool,
    completion_cache: Option<&'a Arc<typed::CompletionCache>>,
    raw_tokens: &'a BTreeSet<u32>,
    operation_fields: Option<&'a BTreeMap<String, Vec<String>>>,
    program: Program,
    typed_context: Option<&'a Value>,
    signatures: typed::Signatures,
    dependencies: BTreeMap<String, TensorOutputDependencies>,
    definition_name: Option<String>,
    definition_index: Option<usize>,
    program_definition_index: Option<usize>,
    definitions: BTreeMap<String, TensorProgram>,
    declarations: rows::metadata::Declarations,
    reusable_prefix: Option<&'a ParsedOperations>,
    capture_prefix: bool,
    parsed_prefix: Option<ParsedOperations>,
    token_budget: Option<rows::budget::Bound<'a>>,
    pending_collection: Cell<Option<rows::budget::Collection>>,
    token_row_capacity: bool,
    source_expression: Option<(&'a [rows::expressions::Parent], usize)>,
    partial_expressions: bool,
    expression_nodes: Option<rows::expressions::Nodes>,
    value_references: bool,
    formal_inputs: bool,
    bound_parameters: bool,
}

struct ExpressionContinuation {
    ancestors: Vec<typed::Ancestor>,
    root: bool,
    partial: Option<Vec<typed::Ancestor>>,
    operation_count: Option<usize>,
}

impl ExpressionContinuation {
    fn borrow<'a>(&'a self, fields: &'a BTreeMap<String, Vec<String>>) -> typed::Continuation<'a> {
        typed::Continuation {
            ancestors: &self.ancestors,
            root: self.root,
            partial: self
                .partial
                .as_ref()
                .map(|ancestors| typed::PartialConstraints { ancestors, fields }),
            expected: None,
            operation_count: self.operation_count,
        }
    }
}

#[derive(Clone, Default)]
struct Program {
    arguments: Option<usize>,
    parameters: usize,
    parameters_complete: bool,
    operations: usize,
    typed: Option<typed::Program>,
}

struct ParsedOperations {
    bytes: Vec<u8>,
    definition_index: Option<usize>,
    program: Program,
    nodes: usize,
}

fn resource_prefix<'a>(
    bytes: &'a [u8],
    retained: &'a BTreeSet<String>,
    ordered: bool,
    raw_tokens: &'a BTreeSet<u32>,
    operation_fields: Option<&'a BTreeMap<String, Vec<String>>>,
    typed_context: Option<&'a Value>,
    planned_output: bool,
    check_single_operation: bool,
    canonical_entry_formals: bool,
    entry_budget: bool,
    output_dependencies: bool,
    frontier_completion: bool,
    entry_parameter_coverage: bool,
    required_parameter_names: bool,
    completion_cache: Option<&'a Arc<typed::CompletionCache>>,
    reusable_prefix: Option<&'a ParsedOperations>,
    capture_prefix: bool,
    token_budget: Option<rows::budget::Bound<'a>>,
    self_delimited: bool,
    token_row_capacity: bool,
    source_expression: Option<(&'a [rows::expressions::Parent], usize)>,
    partial_expressions: bool,
    expression_nodes: Option<rows::expressions::Nodes>,
    value_references: bool,
    feature_output: bool,
    scalar_resource_domains: bool,
    source_root_ownership: bool,
    necessary_continuations: bool,
    scan_signature_domains: bool,
    partial_dependency_domains: bool,
    formal_inputs: bool,
    bound_parameters: bool,
) -> Result<Resources<'a>, serde_json::Error> {
    let mut resources = Resources {
        bytes,
        retained,
        parameters: BTreeMap::new(),
        scalars: 0,
        nodes: 0,
        node_limit: typed_context.map_or(ACQUIRED_NODES, node_limit),
        ordered,
        planned_output,
        self_delimited,
        check_single_operation,
        canonical_entry_formals,
        entry_budget,
        output_dependencies,
        feature_output,
        scalar_resource_domains,
        source_root_ownership,
        necessary_continuations,
        scan_signature_domains,
        partial_dependency_domains,
        frontier_completion,
        entry_parameter_coverage,
        required_parameter_names,
        completion_cache,
        raw_tokens,
        operation_fields,
        program: Program::default(),
        typed_context,
        signatures: typed_context
            .map(|context| {
                context["callees"]
                    .as_object()
                    .unwrap()
                    .iter()
                    .map(|(name, value)| {
                        (
                            name.clone(),
                            serde_json::from_value(value["signature"].clone()).unwrap(),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default(),
        dependencies: if output_dependencies {
            typed_context.unwrap()["callees"]
                .as_object()
                .unwrap()
                .iter()
                .map(|(name, value)| {
                    (
                        name.clone(),
                        serde_json::from_value(value["output_dependencies"].clone()).unwrap(),
                    )
                })
                .collect()
        } else {
            BTreeMap::new()
        },
        definition_name: None,
        definition_index: None,
        program_definition_index: None,
        definitions: BTreeMap::new(),
        declarations: rows::metadata::Declarations::new(typed_context),
        reusable_prefix,
        capture_prefix,
        parsed_prefix: None,
        token_budget,
        pending_collection: Cell::new(None),
        token_row_capacity,
        source_expression,
        partial_expressions,
        expression_nodes,
        value_references,
        formal_inputs,
        bound_parameters,
    };
    let mut decoder = serde_json::Deserializer::from_slice(bytes);
    match (Object {
        resources: &mut resources,
        level: Level::Root,
    })
    .deserialize(&mut decoder)
    {
        Ok(()) => decoder.end()?,
        Err(error) if error.is_eof() => {}
        Err(error) => return Err(error),
    }
    Ok(resources)
}

impl Resources<'_> {
    fn current_expression(&self) -> Option<&rows::expressions::Parent> {
        let (parents, operation) = self.source_expression?;
        let current = parents.last()?;
        (self.definition_index == Some(current.definition_index)
            && self.program_definition_index == self.definition_index
            && self.program.parameters_complete
            && self.program.operations == operation)
            .then_some(current)
    }

    fn expression_children_known(
        &self,
        parent: &rows::expressions::Parent,
        required: &[String],
    ) -> bool {
        required.iter().all(|field| {
            if is_value_reference(field) {
                return parent.selected.contains_key(field)
                    || matches!(&parent.operand, Some(typed::Operand::Value(name)) if name == field);
            }
            if field != "arguments" {
                return true;
            }
            let Some(arguments) = parent.selected.get(field).and_then(Value::as_array) else {
                return false;
            };
            let Some(expected) = parent.selected.get("function")
                .and_then(Value::as_str)
                .and_then(|name| self.signatures.get(name))
                .and_then(|signature| signature.arguments(1).ok())
                .map(|arguments| arguments.len())
            else {
                return false;
            };
            match &parent.operand {
                Some(typed::Operand::Argument(slot)) => {
                    *slot == arguments.len() && arguments.len() + 1 == expected
                }
                _ => arguments.len() == expected,
            }
        })
    }

    fn expression_continuation(&self) -> Option<ExpressionContinuation> {
        self.current_expression()?;
        let (parents, _) = self.source_expression?;
        Some(self.expression_ancestors_continuation(&parents[..parents.len() - 1]))
    }

    fn expression_ancestors_continuation(
        &self,
        parents: &[rows::expressions::Parent],
    ) -> ExpressionContinuation {
        let mut ancestors = Vec::new();
        let mut root = true;
        for parent in parents.iter().rev() {
            let required =
                &self.operation_fields.unwrap()[parent.selected["operation"].as_str().unwrap()];
            let Some(operand) = parent.operand.as_ref().filter(|_| {
                self.expression_children_known(parent, required)
                    && required.iter().all(|field| {
                        is_value_reference(field)
                            || field == "arguments"
                            || parent.selected.contains_key(field)
                    })
            }) else {
                // Future siblings and scalar/array tails are unknown. No
                // prospective default stands in for their source selection.
                root = false;
                break;
            };
            ancestors.push(typed::Ancestor {
                fields: parent.selected.clone(),
                operand: operand.clone(),
            });
        }
        let partial = self.partial_expressions.then(|| {
            parents
                .iter()
                .map(|parent| typed::Ancestor {
                    fields: parent.selected.clone(),
                    operand: parent.operand.as_ref().unwrap().clone(),
                })
                .collect()
        });
        ExpressionContinuation {
            ancestors,
            root,
            partial,
            operation_count: if self.planned_output {
                self.program
                    .typed
                    .as_ref()
                    .and_then(|program| program.planned_output.map(|output| output + 1))
            } else {
                None
            },
        }
    }

    fn admit_expression_reference(
        &self,
        reference: rows::expressions::Reference<'_>,
    ) -> Result<(), serde_json::Error> {
        if !self.value_references
            || self.current_expression().is_none()
            || self.definition_index != Some(reference.definition_index)
            || self.program.operations != reference.operations
        {
            return Err(serde_json::Error::custom(
                "expression reference owner differs",
            ));
        }
        let continuation =
            self.expression_ancestors_continuation(self.source_expression.unwrap().0);
        let program = self.program.typed.as_ref().unwrap();
        let parent = self.current_expression().unwrap();
        let mut decoder = serde_json::Deserializer::from_slice(reference.bytes);
        NumberChoice {
            values: 0..reference.operations,
            extensions: None,
            accepts: |id| {
                if let Some(typed::Operand::Argument(slot)) = &parent.operand {
                    let Some(mut arguments) = parent
                        .selected
                        .get("arguments")
                        .and_then(Value::as_array)
                        .cloned()
                    else {
                        return false;
                    };
                    if arguments.len() != *slot {
                        return false;
                    }
                    arguments.push(json!(id));
                    let Some(signature) = parent
                        .selected
                        .get("function")
                        .and_then(Value::as_str)
                        .and_then(|name| self.signatures.get(name))
                    else {
                        return false;
                    };
                    if program
                        .source_call_arity(
                            signature,
                            &arguments,
                            arguments.len(),
                            [Default::default(); 2],
                        )
                        .is_none()
                    {
                        return false;
                    }
                }
                program.reference_possible(
                    id,
                    &self.signatures,
                    continuation.borrow(self.operation_fields.unwrap()),
                ) && self.token_budget.is_none_or(|bound| {
                    bound.permits_decimal(reference.bytes, id, self.token_obligations(bound.state))
                })
            },
            bytes: reference.bytes,
        }
        .deserialize(&mut decoder)?;
        decoder.end()
    }

    fn admit_expression_ancestors(&self) -> Result<(), serde_json::Error> {
        let Some(parent) = self.current_expression().filter(|parent| !parent.projected) else {
            return Ok(());
        };
        let continuation = self.expression_continuation().unwrap();
        let program = self.program.typed.as_ref().unwrap();
        let viable = self
            .operation_fields
            .unwrap()
            .iter()
            .any(|(name, required)| {
                if !operation_prefix(&parent.tag_prefix, name) {
                    return false;
                }
                let mut fields = parent.selected.clone();
                fields.insert("operation".into(), json!(name));
                let continuation = continuation.borrow(self.operation_fields.unwrap());
                if continuation
                    .partial
                    .is_some_and(|partial| !partial.permits(program, &fields))
                {
                    return false;
                }
                // This candidate still needs source-authored children. Their types
                // cannot be borrowed from earlier postorder values.
                if parent.operand.is_some() || !self.expression_children_known(parent, required) {
                    return true;
                }
                program.possible(&fields, None, &self.signatures, Some(continuation))
            });
        if !viable {
            return Err(serde_json::Error::custom(
                "expression has no compatible source-selected ancestor continuation",
            ));
        }
        Ok(())
    }

    fn admit_expression_parent(
        &self,
        parent: &rows::expressions::Parent,
    ) -> Result<(), serde_json::Error> {
        if self.definition_index != Some(parent.definition_index)
            || self.program_definition_index != self.definition_index
            || !self.program.parameters_complete
        {
            return Err(serde_json::Error::custom(
                "expression parent prerequisite owner differs",
            ));
        }
        let viable = self
            .operation_fields
            .unwrap()
            .iter()
            .any(|(name, required)| {
                operation_prefix(&parent.tag_prefix, name)
                    && self.expression_parent_domains(parent, name, required)
            });
        if !viable {
            return Err(serde_json::Error::custom(
                "expression parent has no compatible known operand domain",
            ));
        }
        Ok(())
    }

    fn expression_parent_domains(
        &self,
        parent: &rows::expressions::Parent,
        tag: &str,
        required: &[String],
    ) -> bool {
        required.iter().all(|field| {
            // Children are source expressions, not unavailable earlier
            // values. Only their independent resource domains are known.
            if is_value_reference(field) || field == "arguments" {
                return true;
            }
            match field.as_str() {
                "function" => self.signatures.iter().any(|(name, signature)| {
                    (!self.scan_signature_domains
                        || tag != "scan"
                        || signature.scan_widths().is_some())
                        && parent
                            .function_prefix
                            .as_ref()
                            .is_none_or(|prefix| operation_prefix(prefix, name))
                }),
                "token_ids" => !self.raw_tokens.is_empty(),
                _ => reference_extent(&self.program, field) != Some(0),
            }
        })
    }

    fn unplaced_producer_rows(&self) -> usize {
        let mut read = BTreeSet::new();
        let mut called = BTreeSet::new();
        // A supplied entry formal is already available without a source row.
        // Actual output dependence is still checked by complete_entry.
        let mut input = self.formal_inputs;
        let current = self
            .program
            .typed
            .as_ref()
            .filter(|_| self.program_definition_index == self.definition_index);
        for body in self
            .definitions
            .values()
            .chain(current.map(|program| &program.body))
        {
            for operation in &body.operations {
                if let Some(weight) = operation.parameter() {
                    if let Some(parameter) = body.parameters.get(weight) {
                        read.insert(parameter.name.as_str());
                    }
                }
                if let Some(name) = operation.callee() {
                    called.insert(name);
                    input |= self
                        .dependencies
                        .get(name)
                        .is_some_and(|facts| facts.has_input());
                }
                input |= matches!(
                    operation,
                    TensorOperation::Argument { .. } | TensorOperation::TokenIndicators { .. }
                );
            }
        }
        // Bound declarations get their canonical reads from the reader, not
        // authored rows. Otherwise each unread name needs Parameter or Linear.
        // Every not-yet-called new definition still needs its own Call or Scan.
        let constants = if self.bound_parameters {
            0
        } else {
            self.declarations
                .keys()
                .filter(|name| !self.retained.contains(*name) && !read.contains(name.as_str()))
                .count()
        };
        let calls = self
            .definitions
            .keys()
            .filter(|name| {
                Some(name.as_str()) != self.typed_context.unwrap()["entrypoint"].as_str()
                    && !called.contains(name.as_str())
            })
            .count();
        let pending_helper = self.definition_name.as_deref().is_some_and(|name| {
            Some(name) != self.typed_context.unwrap()["entrypoint"].as_str()
                && !self.definitions.contains_key(name)
                && !called.contains(name)
        });
        constants + calls + usize::from(pending_helper) + usize::from(!input)
    }

    fn validate_structured_indices(
        &self,
        record: &rows::indices::Record,
    ) -> Result<(), serde_json::Error> {
        let maximum = maximum_width(self.typed_context.unwrap());
        // Opening the next definition advances its index before its new name
        // is complete. Previous descriptors belong to the saved body then.
        if self.definition_index == Some(record.target.definition_index) {
            if self.definition_name.as_deref() != Some(record.target.definition.as_str())
                || record.target.input >= record.target.operation
            {
                return Err(serde_json::Error::custom(
                    "structured indices definition or operation differs",
                ));
            }
            let columns = self
                .program
                .typed
                .as_ref()
                .unwrap()
                .input_columns(record.target.input)
                .ok_or_else(|| serde_json::Error::custom("structured indices input is absent"))?;
            record
                .pattern
                .validate_input(columns, maximum)
                .map_err(serde_json::Error::custom)
        } else {
            let body = self
                .definitions
                .get(&record.target.definition)
                .ok_or_else(|| {
                    serde_json::Error::custom("structured indices definition is absent")
                })?;
            record
                .validate_body(body, &self.signatures, maximum)
                .map_err(serde_json::Error::custom)
        }
    }

    fn permits_token_budget(&self, count: Option<usize>) -> bool {
        let Some(bound) = self.token_budget else {
            return true;
        };
        if count.is_some() && self.definition_index != Some(bound.state.definition) {
            return true;
        }
        if self.self_delimited && !bound.permits_unplaced_rows(self.unplaced_producer_rows()) {
            return false;
        }
        bound.permits_fields(
            count,
            self.token_obligations(bound.state),
            self.pending_collection.get(),
            |unit| {
                bound
                    .state
                    .collection_choices
                    .then(|| self.token_field_sections(unit))
                    .flatten()
            },
        )
    }

    fn token_field_sections(
        &self,
        unit: &rows::budget::Unit,
    ) -> Option<Vec<rows::budget::Section>> {
        use rows::budget::{Atom, Section, Unit};
        let field = |material: &Map<String, Value>, name: &str, continuation, expressions: bool| {
            if matches!(name, "indices" | "token_ids") {
                return match self.program.typed.as_ref().unwrap().array_minimum(
                    material,
                    name,
                    continuation,
                ) {
                    Ok(minimum) => Section::collection(
                        minimum,
                        name == "indices",
                        self.token_budget.unwrap().atom_capacity(),
                    ),
                    Err(_) => Section {
                        alternatives: Vec::new(),
                    },
                };
            }
            let minimum = if expressions {
                rows::budget::expression_field(name, self.value_references, None)
            } else {
                rows::budget::field(name)
            };
            let Unit::Bytes(atoms) = minimum else {
                unreachable!()
            };
            Section::one(atoms)
        };
        if let Unit::RowTag {
            prefix, opening, ..
        } = unit
        {
            let program = self.program.typed.as_ref()?;
            let mut after_key = vec![b':'];
            after_key.extend(prefix);
            let mut alternatives = Vec::new();
            for (name, required) in self.operation_fields? {
                let Some(tail) = operation_tag_tail(&after_key, name) else {
                    continue;
                };
                let material = Map::from_iter([("operation".into(), json!(name))]);
                if required
                    .iter()
                    .any(|field| reference_extent(&self.program, field) == Some(0))
                    || !program.possible(&material, None, &self.signatures, None)
                {
                    continue;
                }
                let mut atoms = Vec::new();
                if *opening {
                    atoms.push(Atom::Byte(b'['));
                }
                if tail.opening_quote {
                    atoms.push(Atom::Byte(b'"'));
                }
                atoms.extend(std::iter::repeat_n(Atom::Letter, tail.letters));
                if tail.closing_quote {
                    atoms.push(Atom::Byte(b'"'));
                }
                let mut rows = vec![atoms];
                for name in required.iter().skip(1) {
                    let choices = field(&material, name, None, false);
                    rows = rows
                        .into_iter()
                        .flat_map(|row| {
                            choices.alternatives.iter().map(move |choice| {
                                let mut row = row.clone();
                                row.push(Atom::Byte(b','));
                                row.extend(choice);
                                row
                            })
                        })
                        .collect();
                }
                // Keep each operation's typed domain and complete field tail
                // in one branch. Coverage cannot splice different operations.
                for mut row in rows {
                    row.push(Atom::Byte(b']'));
                    alternatives.push(row);
                }
            }
            return Some(vec![Section { alternatives }]);
        }
        let (material, continuation, required, expressions) = match unit {
            Unit::RowField { selected, .. } => (Cow::Borrowed(selected), None, None, false),
            Unit::Field { parent: index, .. } | Unit::Tail { parent: index, .. } => {
                let (parents, _) = self.source_expression?;
                let parent = parents.get(*index)?;
                let mut candidates =
                    self.operation_fields
                        .unwrap()
                        .iter()
                        .filter(|(name, fields)| {
                            operation_prefix(&parent.tag_prefix, name)
                                && self.expression_parent_domains(parent, name, fields)
                        });
                let (name, required) = candidates.next()?;
                // Unselected catalogue alternatives keep the previous optimistic
                // suffix. A unique domain applies before the tag's closing quote too.
                if candidates.next().is_some() {
                    return None;
                }
                let mut material = parent.selected.clone();
                material.insert("operation".into(), json!(name));
                (
                    Cow::Owned(material),
                    Some(self.expression_ancestors_continuation(&parents[..*index])),
                    Some(required),
                    true,
                )
            }
            _ => return None,
        };
        let continuation = continuation
            .as_ref()
            .map(|value| value.borrow(self.operation_fields.unwrap()));
        let field = |name: &str| field(&material, name, continuation, expressions);
        match unit {
            Unit::Field { name, .. } | Unit::RowField { name, .. } => Some(vec![field(name)]),
            Unit::Tail {
                first,
                leading_comma,
                ..
            } => {
                let mut sections = Vec::new();
                for (position, name) in required.unwrap().iter().enumerate().skip(*first) {
                    if *leading_comma || position != *first {
                        sections.push(Section::text(","));
                    }
                    sections.push(field(name));
                }
                sections.push(Section::text("]"));
                Some(sections)
            }
            _ => None,
        }
    }

    fn token_obligations(&self, state: &rows::budget::State) -> rows::budget::Obligations {
        let mut parameters = rows::budget::Obligations::default();
        if state.entry || state.entry_pending {
            if let Some(producers) = self
                .required_entry()
                .ok()
                .flatten()
                .and_then(|required| required.producers(&self.dependencies))
            {
                parameters.minimum_rows = producers.calls.len()
                    + if self.bound_parameters {
                        0
                    } else {
                        producers.parameters.len()
                    }
                    + usize::from(
                        !self.formal_inputs
                            && !producers
                                .calls
                                .iter()
                                .any(|name| self.dependencies[name].tokens),
                    );
                let mut missing = producers.parameters;
                if state.entry && self.program_definition_index == Some(state.definition) {
                    if let Some(program) = &self.program.typed {
                        missing.retain(|name| {
                            !program
                                .body
                                .parameters
                                .iter()
                                .any(|parameter| &parameter.name == name)
                        });
                    }
                }
                parameters.missing = missing.len();
                let namespace = self.typed_context.unwrap()["parameter_prefix"]
                    .as_str()
                    .unwrap();
                parameters.symbols = missing
                    .iter()
                    .map(|name| {
                        name.strip_prefix(namespace)
                            .filter(|local| rows::metadata::is_local(local))
                            .map(str::len)
                            .unwrap_or_else(|| {
                                "retained".len()
                                    + name
                                        .bytes()
                                        .filter(|byte| {
                                            byte.is_ascii_alphanumeric() || *byte == b'_'
                                        })
                                        .count()
                            })
                    })
                    .min()
                    .unwrap_or(0);
                parameters.rank = missing
                    .iter()
                    .filter_map(|name| self.declarations.get(name))
                    .map(|parameter| parameter.shape.len())
                    .min()
                    .unwrap_or(0);
            }
        }
        parameters
    }

    fn permits_output_plan(&self, output: usize) -> bool {
        if self.planned_output && self.source_expression.is_some() {
            if let Some(nodes) = self.expression_nodes.filter(|nodes| {
                nodes.current_root_pending
                    && (!self.source_root_ownership
                        || self.definition_index == Some(nodes.definition_index))
            }) {
                // Before this body starts, its declared lowered operations
                // each need a source occurrence. Other pending roots retain
                // their independent reservation; do not charge this root twice.
                // The source cursor can already own the next definition while
                // this parser rereads a closed helper's output.
                let future = nodes.pending_roots.saturating_sub(1);
                if output + 1 > self.node_limit.saturating_sub(nodes.spent + future) {
                    return false;
                }
            }
        }
        if !self.permits_token_budget(Some(output + 1)) {
            return false;
        }
        let program = self.program.typed.as_ref().unwrap();
        if output == 0 && self.check_single_operation {
            // The same final-slot predicate applies to both canonical output
            // zero and source operation_count one, without changing the body.
            let mut candidate = program.clone();
            candidate.planned_output = Some(0);
            if !self.operation_fields.unwrap().keys().any(|tag| {
                let mut fields = serde_json::Map::new();
                fields.insert("operation".into(), json!(tag));
                candidate.possible(&fields, None, &self.signatures, None)
            }) {
                return false;
            }
        }
        program.permits_plan(output, &self.signatures)
    }

    fn permits_operation_count_prefix(&self, bytes: &[u8]) -> Result<(), serde_json::Error> {
        let choice = NumberChoice {
            values: 1..self.node_limit - self.nodes + 1,
            extensions: None,
            accepts: |count| self.permits_output_plan(count - 1),
            bytes,
        };
        if bytes.trim_ascii().is_empty() {
            if choice.permits_prefix("") {
                return Ok(());
            }
            return Err(serde_json::Error::custom(
                "operation count has no compatible decimal continuation",
            ));
        }
        let mut decoder = serde_json::Deserializer::from_slice(bytes);
        choice.deserialize(&mut decoder)?;
        decoder.end()
    }

    fn remember_operations(&mut self, end: usize) {
        let previous = self.parsed_prefix.as_ref().or(self.reusable_prefix);
        if previous.is_some_and(|state| state.bytes.len() >= end) {
            return;
        }
        let Some(available) = ACQUIRED_SOURCE_BYTES
            .checked_sub(end)
            .and_then(|bytes| bytes.checked_sub(std::mem::size_of::<ParsedOperations>()))
        else {
            return;
        };
        let Some(program) = &self.program.typed else {
            return;
        };
        if program.fits_prefix_cache(available) {
            self.parsed_prefix = Some(ParsedOperations {
                bytes: self.bytes[..end].to_vec(),
                definition_index: self.definition_index,
                program: self.program.clone(),
                nodes: self.nodes,
            });
        }
    }

    fn entry_requirements(&self) -> Result<Option<typed::EntryRequirements>, String> {
        if !self.entry_budget
            || self.definition_name.as_deref()
                != self
                    .typed_context
                    .and_then(|context| context["entrypoint"].as_str())
        {
            return Ok(None);
        }
        self.required_entry()
    }

    fn required_entry(&self) -> Result<Option<typed::EntryRequirements>, String> {
        let mut calls = self.definitions.keys().cloned().collect::<BTreeSet<_>>();
        let mut parameters = self
            .declarations
            .keys()
            .filter(|name| !self.retained.contains(*name))
            .cloned()
            .collect::<BTreeSet<_>>();
        if self.output_dependencies {
            return Ok(Some(typed::EntryRequirements { calls, parameters }));
        }
        // Callee-first order makes the new-definition graph acyclic. Roots need
        // direct entry calls; all other new helpers become reachable through them.
        // Reads in any helper are therefore covered by those required calls.
        for body in self.definitions.values() {
            for operation in &body.operations {
                if let Some(name) = operation.callee() {
                    calls.remove(name);
                }
                if let Some(weight) = operation.parameter() {
                    let parameter = body
                        .parameters
                        .get(weight)
                        .ok_or_else(|| "unknown acquired parameter reference".to_owned())?;
                    parameters.remove(&parameter.name);
                }
            }
        }
        Ok(Some(typed::EntryRequirements { calls, parameters }))
    }

    fn completion_state(&self) -> Result<Value, String> {
        // A newly opened definition has no shape facts until its own signature
        // completes, even while the parser still retains the preceding body.
        let program = self
            .program
            .typed
            .as_ref()
            .filter(|_| self.program_definition_index == self.definition_index);
        let mut read = BTreeSet::new();
        for body in self
            .definitions
            .values()
            .chain(program.map(|program| &program.body))
        {
            for operation in &body.operations {
                if let Some(id) = operation.parameter() {
                    let parameter = body
                        .parameters
                        .get(id)
                        .ok_or_else(|| "unknown acquired parameter reference".to_owned())?;
                    read.insert(&parameter.name);
                }
            }
        }
        // These are reads anywhere in completed operations, not reachability
        // from the entry. The constructor's final usage gate remains separate.
        let unread = self
            .declarations
            .keys()
            .filter(|name| !self.retained.contains(*name) && !read.contains(name))
            .count();
        Ok(json!({
            "version": 1,
            "definition_index": self.definition_index,
            "required_output": program.map(typed::Program::required_output).transpose()?,
            "last_value": program.and_then(typed::Program::last_value),
            "compatible_outputs": program.map_or(0, |program| program.outputs().len()),
            "unread_constants": unread,
            "entry_completed": self.definitions.contains_key(
                self.typed_context.unwrap()["entrypoint"].as_str().unwrap()
            ),
        }))
    }

    fn complete_entry(&self) -> Result<(), String> {
        let Some(context) = self.typed_context else {
            return Ok(());
        };
        let entry = context["entrypoint"].as_str().unwrap();
        if self.definition_name.as_deref() != Some(entry) {
            return Ok(());
        }
        let program = &self.program.typed.as_ref().unwrap().body;
        if self.feature_output
            && !self
                .program
                .typed
                .as_ref()
                .unwrap()
                .entry_feature_possible(program.output)
        {
            return Err("new entry feature has no possible finite nonzero output".into());
        }
        if self.output_dependencies {
            let dependencies = self.program.typed.as_ref().unwrap().output_dependencies()?;
            if !dependencies.has_input()
                || self
                    .definitions
                    .keys()
                    .any(|name| !dependencies.definitions.contains(name))
                || self.declarations.keys().any(|name| {
                    !self.retained.contains(name) && !dependencies.parameters.contains(name)
                })
            {
                return Err(
                    "new definitions, constants and an input must reach the entry output".into(),
                );
            }
            return Ok(());
        }
        let usage = definition_usage(entry, |name| {
            if name == entry {
                Ok(Some(program))
            } else if let Some(body) = self.definitions.get(name) {
                Ok(Some(body))
            } else if self.signatures.contains_key(name) {
                Ok(None)
            } else {
                Err(xlog_core::XlogError::Compilation(
                    "callee must precede its caller".into(),
                ))
            }
        })
        .map_err(|error| error.to_string())?;
        if self
            .definitions
            .keys()
            .any(|name| !usage.definitions.contains(name))
            || self
                .declarations
                .keys()
                .any(|name| !self.retained.contains(name) && !usage.parameters.contains(name))
        {
            return Err("entry has unreachable definitions or unread new constants".into());
        }
        Ok(())
    }
}

fn next_key<'de, A: MapAccess<'de>>(
    map: &mut A,
    bytes: &[u8],
    raw: bool,
) -> Result<Option<(String, Option<usize>)>, A::Error> {
    if raw {
        let Some(key) = map.next_key::<&'de serde_json::value::RawValue>()? else {
            return Ok(None);
        };
        let offset = key.get().as_bytes().as_ptr_range().end as usize - bytes.as_ptr() as usize;
        let key = serde_json::from_str::<String>(key.get()).map_err(A::Error::custom)?;
        Ok(Some((key, Some(offset))))
    } else {
        Ok(map.next_key::<String>()?.map(|key| (key, None)))
    }
}

fn value_prefix(bytes: &[u8], expected: &[u8]) -> bool {
    let bytes = bytes.trim_ascii_start();
    if bytes.is_empty() {
        return true;
    }
    let Some(bytes) = bytes.strip_prefix(b":") else {
        return false;
    };
    let bytes = bytes.trim_ascii_start();
    let count = bytes.len().min(expected.len());
    bytes[..count] == expected[..count]
}

#[derive(Clone, Copy)]
enum Level {
    Root,
    Definition,
    Body,
    Program,
}

struct Object<'a, 'b> {
    resources: &'a mut Resources<'b>,
    level: Level,
}

impl<'de> DeserializeSeed<'de> for Object<'_, '_> {
    type Value = ();
    fn deserialize<D: serde::Deserializer<'de>>(self, decoder: D) -> Result<(), D::Error> {
        if matches!(self.level, Level::Program) {
            self.resources.program = Program::default();
        }
        decoder.deserialize_map(self)
    }
}

impl<'de> Visitor<'de> for Object<'_, '_> {
    type Value = ();
    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("numerical definition object")
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        if matches!(self.level, Level::Definition) {
            self.resources.definition_index =
                Some(self.resources.definition_index.map_or(0, |index| index + 1));
        }
        while let Some((key, offset)) = next_key(
            &mut map,
            self.resources.bytes,
            self.resources.typed_context.is_some(),
        )? {
            match (self.level, key.as_str()) {
                (Level::Root, "definitions") => map.next_value_seed(Array {
                    resources: self.resources,
                    kind: Items::Definitions,
                })?,
                (Level::Definition, "name") if self.resources.typed_context.is_some() => {
                    let name = map.next_value::<String>()?;
                    if self.resources.signatures.contains_key(&name) {
                        return Err(A::Error::custom("definition identity is already present"));
                    }
                    self.resources.definition_name = Some(name);
                }
                (Level::Definition, "params" | "return_type")
                    if self.resources.typed_context.is_some() =>
                {
                    let program = self.resources.program.typed.as_ref().ok_or_else(|| {
                        A::Error::custom("numerical body must precede formal types")
                    })?;
                    let context = self.resources.typed_context.unwrap();
                    let expected = if !self.resources.canonical_entry_formals
                        && self.resources.definition_name.as_deref()
                            == context["entrypoint"].as_str()
                    {
                        serde_json::to_vec(
                            &context[if key == "params" {
                                "params"
                            } else {
                                "return_type"
                            }],
                        )
                        .map_err(A::Error::custom)?
                    } else {
                        // Compact codecs serialize these structs directly.
                        // A context Value sorts object keys and has different
                        // bytes despite representing the same entry ABI.
                        let (params, result) = FuncDef::numerical_types(
                            &program.body.signature,
                            program.body.vocabulary,
                            program.body.max_context,
                        )
                        .map_err(A::Error::custom)?;
                        if key == "params" {
                            serde_json::to_vec(&params)
                        } else {
                            serde_json::to_vec(&result)
                        }
                        .map_err(A::Error::custom)?
                    };
                    if !value_prefix(&self.resources.bytes[offset.unwrap()..], &expected) {
                        return Err(A::Error::custom(
                            "formal type prefix differs from the numerical ABI",
                        ));
                    }
                    map.next_value::<IgnoredAny>()?;
                }
                (Level::Definition, "is_private") if self.resources.typed_context.is_some() => {
                    let raw = map.next_value::<&'de serde_json::value::RawValue>()?;
                    let end = raw.get().as_bytes().as_ptr_range().end as usize
                        - self.resources.bytes.as_ptr() as usize;
                    if self.resources.definition_name.as_deref()
                        == self.resources.typed_context.unwrap()["entrypoint"].as_str()
                    {
                        let rest = self.resources.bytes[end..].trim_ascii_start();
                        if rest
                            .strip_prefix(b"}")
                            .is_some_and(|rest| rest.trim_ascii_start().starts_with(b","))
                        {
                            return Err(A::Error::custom("entry must be the last definition"));
                        }
                    }
                }
                (Level::Definition, "body") => map.next_value_seed(Object {
                    resources: self.resources,
                    level: Level::Body,
                })?,
                (Level::Body, "Numerical") => map.next_value_seed(Object {
                    resources: self.resources,
                    level: Level::Program,
                })?,
                (Level::Program, "signature") if self.resources.ordered => {
                    let signature = map.next_value::<TensorSignature>()?;
                    let arguments = signature.arguments(1).map_err(A::Error::custom)?.len();
                    self.resources.program.arguments = Some(arguments);
                    if let Some(context) = self.resources.typed_context {
                        self.resources.program.typed = Some(typed::Program::new(
                            signature,
                            context["vocabulary"].as_u64().unwrap() as usize,
                            context["max_context"].as_u64().unwrap() as usize,
                            self.resources.raw_tokens.iter().copied().collect(),
                            maximum_width(context),
                        ));
                        let program = self.resources.program.typed.as_mut().unwrap();
                        program.scalar_resource_domains = self.resources.scalar_resource_domains;
                        program.partial_dependency_domains =
                            self.resources.partial_dependency_domains;
                        program.necessary_continuations = self.resources.necessary_continuations;
                        if self.resources.self_delimited {
                            // Every helper leaves the later entry's bindings
                            // and at least one authored row in the shared cap.
                            let entry = context["entrypoint"].as_str().unwrap();
                            let reserve =
                                if self.resources.definition_name.as_deref() != Some(entry) {
                                    let bindings = if self.resources.formal_inputs {
                                        serde_json::from_value::<TensorSignature>(
                                            context["signature"].clone(),
                                        )
                                        .map_err(A::Error::custom)?
                                        .arguments(1)
                                        .map_err(A::Error::custom)?
                                        .len()
                                    } else {
                                        0
                                    };
                                    bindings + 1
                                } else {
                                    0
                                };
                            let capacity = (self.resources.node_limit - self.resources.nodes)
                                .saturating_sub(reserve);
                            if self.resources.formal_inputs && capacity <= arguments {
                                return Err(A::Error::custom(
                                    "formal bindings leave no acquired node for a source row",
                                ));
                            }
                            self.resources.program.typed.as_mut().unwrap().row_allowance =
                                Some(capacity);
                        }
                        if self.resources.output_dependencies {
                            let feature_output = self.resources.feature_output
                                && self.resources.definition_name.as_deref()
                                    == context["entrypoint"].as_str();
                            self.resources
                                .program
                                .typed
                                .as_mut()
                                .unwrap()
                                .set_output_dependencies(
                                    self.resources.dependencies.clone(),
                                    self.resources.frontier_completion,
                                    self.resources.completion_cache.cloned(),
                                    context["version"] == 3,
                                    context["dependency_contract"] == "output-dependencies-v3",
                                    feature_output,
                                );
                        }
                        self.resources.program_definition_index = self.resources.definition_index;
                    }
                }
                (Level::Program, "parameters") => {
                    if self.resources.required_parameter_names {
                        let required = self
                            .resources
                            .entry_requirements()
                            .map_err(A::Error::custom)?;
                        if let Some(program) = &mut self.resources.program.typed {
                            program.entry_requirements = required;
                        }
                    }
                    map.next_value_seed(Array {
                        resources: self.resources,
                        kind: Items::Parameters,
                    })?;
                    self.resources.program.parameters_complete = true;
                    let required = self
                        .resources
                        .entry_requirements()
                        .map_err(A::Error::custom)?;
                    if let Some(program) = &mut self.resources.program.typed {
                        program.entry_requirements = required;
                        if self.resources.entry_parameter_coverage
                            && !program.entry_parameters_available()
                        {
                            return Err(A::Error::custom(
                                "entry parameter table omits required physical parameters",
                            ));
                        }
                    }
                    let bindings = if self.resources.formal_inputs {
                        self.resources.program.arguments.unwrap()
                    } else {
                        0
                    } + if self.resources.bound_parameters {
                        self.resources.program.parameters
                    } else {
                        0
                    };
                    if self.resources.bound_parameters
                        && self
                            .resources
                            .program
                            .typed
                            .as_ref()
                            .unwrap()
                            .row_allowance
                            .is_some_and(|capacity| capacity <= bindings)
                    {
                        return Err(A::Error::custom(
                            "formal and parameter bindings leave no acquired node for a source row",
                        ));
                    }
                    if let Some(bound) = self.resources.token_budget.filter(|bound| {
                        self.resources.token_row_capacity
                            && self.resources.definition_index == Some(bound.state.definition)
                    }) {
                        // Declarations are now known, while every operation's
                        // partial tag and operand still uses this same Program.
                        let capacity = self
                            .resources
                            .program
                            .typed
                            .as_ref()
                            .unwrap()
                            .row_allowance
                            .unwrap();
                        // The suffix owner counts authored rows only; the
                        // typed owner counts the canonical bindings as well.
                        if let Some(rows) = bound.row_capacity(
                            capacity.saturating_sub(bindings),
                            self.resources.token_obligations(bound.state),
                        ) {
                            if self.resources.formal_inputs && rows == 0 {
                                return Err(A::Error::custom(
                                    "remaining original IDs cannot cover a nonempty source body",
                                ));
                            }
                            self.resources.program.typed.as_mut().unwrap().row_allowance =
                                Some(bindings + rows);
                        }
                    }
                }
                (Level::Program, "operations") => {
                    if self.resources.ordered
                        && (self.resources.program.arguments.is_none()
                            || !self.resources.program.parameters_complete)
                    {
                        return Err(A::Error::custom(
                            "signature and parameters must precede operations",
                        ));
                    }
                    if self.resources.planned_output
                        && self
                            .resources
                            .program
                            .typed
                            .as_ref()
                            .is_none_or(|program| program.planned_output.is_none())
                    {
                        return Err(A::Error::custom("output must precede operations"));
                    }
                    map.next_value_seed(Array {
                        resources: self.resources,
                        kind: Items::Operations,
                    })?;
                }
                (Level::Program, "output") if self.resources.ordered => {
                    if self.resources.self_delimited && !self.resources.planned_output {
                        let output = self
                            .resources
                            .program
                            .operations
                            .checked_sub(1)
                            .ok_or_else(|| {
                                A::Error::custom("numerical operations must be nonempty")
                            })?;
                        let choice = map.next_value_seed(NumberChoice {
                            extensions: None,
                            values: output..output + 1,
                            accepts: |value| value == output,
                            bytes: self.resources.bytes,
                        })?;
                        self.resources.program.typed.as_mut().unwrap().body.output = choice.value;
                    } else if self.resources.planned_output {
                        if self.resources.program.arguments.is_none()
                            || !self.resources.program.parameters_complete
                            || self.resources.program.operations != 0
                        {
                            return Err(A::Error::custom(
                                "output must follow signature and parameters, before operations",
                            ));
                        }
                        let choice = map.next_value_seed(NumberChoice {
                            extensions: None,
                            values: 0..self.resources.node_limit - self.resources.nodes,
                            accepts: |output| self.resources.permits_output_plan(output),
                            bytes: self.resources.bytes,
                        })?;
                        // An EOF decimal is still a prefix, not a chosen slot.
                        if choice.end < self.resources.bytes.len() {
                            let program = self.resources.program.typed.as_mut().unwrap();
                            if program.planned_output.is_some() {
                                return Err(A::Error::custom("output slot is already chosen"));
                            }
                            program.body.output = choice.value;
                            program.planned_output = Some(choice.value);
                        }
                    } else if let Some(program) = &self.resources.program.typed {
                        let outputs = program.outputs();
                        let choice = map.next_value_seed(NumberChoice {
                            extensions: None,
                            values: 0..program.body.operations.len(),
                            accepts: |output| outputs.contains(&output),
                            bytes: self.resources.bytes,
                        })?;
                        self.resources.program.typed.as_mut().unwrap().body.output = choice.value;
                    } else {
                        map.next_value_seed(Index {
                            extent: self.resources.program.operations,
                        })?;
                    }
                }
                _ => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }
        if matches!(self.level, Level::Definition) {
            if let (Some(name), Some(program)) = (
                &self.resources.definition_name,
                &self.resources.program.typed,
            ) {
                if self.resources.output_dependencies {
                    let mut dependencies =
                        program.output_dependencies().map_err(A::Error::custom)?;
                    dependencies.definitions.insert(name.clone());
                    self.resources
                        .dependencies
                        .insert(name.clone(), dependencies);
                }
                self.resources
                    .signatures
                    .insert(name.clone(), program.body.signature.clone());
                self.resources
                    .definitions
                    .insert(name.clone(), program.body.clone());
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum Items {
    Definitions,
    Parameters,
    Operations,
}
struct Array<'a, 'b> {
    resources: &'a mut Resources<'b>,
    kind: Items,
}

impl<'de> DeserializeSeed<'de> for Array<'_, '_> {
    type Value = ();
    fn deserialize<D: serde::Deserializer<'de>>(self, decoder: D) -> Result<(), D::Error> {
        decoder.deserialize_seq(self)
    }
}
impl<'de> Visitor<'de> for Array<'_, '_> {
    type Value = ();
    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("numerical definition array")
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<(), A::Error> {
        if matches!(self.kind, Items::Operations) {
            if let Some(state) = self.resources.reusable_prefix.filter(|state| {
                state.definition_index == self.resources.definition_index
                    && self.resources.bytes.starts_with(&state.bytes)
            }) {
                // These exact bytes, through a visible following comma, have
                // already passed this visitor and canonical typed insertion.
                // Consume their syntax; resume semantic checks at the tail.
                // Canonical counts include the reader's formal prelude, so
                // restoring this prefix neither seeds nor charges it again.
                for _ in 0..state.program.operations {
                    sequence.next_element::<IgnoredAny>()?;
                }
                let row_allowance = self
                    .resources
                    .program
                    .typed
                    .as_ref()
                    .and_then(|program| program.row_allowance);
                self.resources.program = state.program.clone();
                if self.resources.token_row_capacity {
                    // The current hypothetical remainder owns capacity; cached
                    // operation facts cannot restore an earlier, larger limit.
                    let program = self.resources.program.typed.as_mut().unwrap();
                    program.row_allowance = row_allowance;
                    if row_allowance.is_some_and(|rows| {
                        program.body.operations.len() > rows
                            || (program.body.operations.len() == rows
                                && rows
                                    .checked_sub(1)
                                    .is_none_or(|output| !program.outputs().contains(&output)))
                    }) {
                        return Err(A::Error::custom(
                            "cached operations exceed the original-ID output capacity",
                        ));
                    }
                }
                self.resources.nodes = state.nodes;
            }
        }
        while sequence
            .next_element_seed(Item {
                resources: self.resources,
                kind: self.kind,
            })?
            .is_some()
        {}
        if matches!(self.kind, Items::Operations)
            && self
                .resources
                .program
                .typed
                .as_ref()
                .is_some_and(|program| program.outputs().is_empty())
        {
            return Err(A::Error::custom(
                "operations have no output compatible with the signature",
            ));
        }
        if matches!(self.kind, Items::Operations) {
            if self.resources.self_delimited && !self.resources.planned_output {
                let output = self
                    .resources
                    .program
                    .operations
                    .checked_sub(1)
                    .ok_or_else(|| A::Error::custom("numerical operations must be nonempty"))?;
                let program = self.resources.program.typed.as_mut().unwrap();
                if !program.outputs().contains(&output) {
                    return Err(A::Error::custom(
                        "last operation does not satisfy the output contract",
                    ));
                }
                program.body.output = output;
            } else if self.resources.planned_output {
                let program = self.resources.program.typed.as_ref().unwrap();
                if program.planned_output != self.resources.program.operations.checked_sub(1)
                    || !program.outputs().contains(&program.body.output)
                {
                    return Err(A::Error::custom(
                        "operations must end at the chosen compatible output slot",
                    ));
                }
            }
            self.resources.complete_entry().map_err(A::Error::custom)?;
        }
        if matches!(self.kind, Items::Definitions) {
            if let Some(context) = self.resources.typed_context {
                if !self
                    .resources
                    .definitions
                    .contains_key(context["entrypoint"].as_str().unwrap())
                {
                    return Err(A::Error::custom("definitions must end with the entry"));
                }
            }
        }
        Ok(())
    }
}
struct Item<'a, 'b> {
    resources: &'a mut Resources<'b>,
    kind: Items,
}
impl<'de> DeserializeSeed<'de> for Item<'_, '_> {
    type Value = ();
    fn deserialize<D: serde::Deserializer<'de>>(self, decoder: D) -> Result<(), D::Error> {
        match self.kind {
            Items::Definitions => {
                if self.resources.typed_context.is_some_and(|context| {
                    self.resources
                        .definitions
                        .contains_key(context["entrypoint"].as_str().unwrap())
                }) {
                    return Err(D::Error::custom("entry must be the last definition"));
                }
                if self.resources.nodes >= self.resources.node_limit {
                    return Err(D::Error::custom("no nodes remain for another definition"));
                }
                Object {
                    resources: self.resources,
                    level: Level::Definition,
                }
                .deserialize(decoder)
            }
            Items::Parameters => decoder.deserialize_map(Parameter {
                resources: self.resources,
            }),
            Items::Operations => {
                if self.resources.planned_output
                    && self.resources.program.typed.as_ref().is_none_or(|program| {
                        program
                            .planned_output
                            .is_none_or(|output| self.resources.program.operations > output)
                    })
                {
                    return Err(D::Error::custom("operations exceed the chosen output slot"));
                }
                self.resources.nodes += 1;
                if self.resources.nodes > self.resources.node_limit {
                    return Err(D::Error::custom("acquired node budget exceeded"));
                }
                let mut prefix_end = None;
                if self.resources.ordered {
                    let continuation = self.resources.expression_continuation();
                    let parsed = decoder.deserialize_map(Operation {
                        program: &self.resources.program,
                        raw_tokens: self.resources.raw_tokens,
                        bytes: self.resources.bytes,
                        operation_fields: self.resources.operation_fields,
                        signatures: &self.resources.signatures,
                        capture_prefix: self.resources.capture_prefix,
                        source_fields: self
                            .resources
                            .current_expression()
                            .map(|parent| &parent.selected),
                        continuation: continuation.as_ref().map(|continuation| {
                            continuation.borrow(self.resources.operation_fields.unwrap())
                        }),
                        pending_collection: self
                            .resources
                            .token_budget
                            .filter(|bound| bound.typed_collections && bound.state.literal_array)
                            .map(|_| &self.resources.pending_collection),
                    })?;
                    if let (Some(program), Some(operation)) =
                        (&mut self.resources.program.typed, parsed.operation)
                    {
                        program
                            .push(operation, &self.resources.signatures)
                            .map_err(D::Error::custom)?;
                    }
                    prefix_end = parsed.following_comma;
                } else {
                    IgnoredAny::deserialize(decoder)?;
                }
                self.resources.program.operations += 1;
                if let Some(end) = prefix_end {
                    self.resources.remember_operations(end);
                }
                Ok(())
            }
        }
    }
}

struct Parameter<'a, 'b> {
    resources: &'a mut Resources<'b>,
}
impl<'de> Visitor<'de> for Parameter<'_, '_> {
    type Value = ();
    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FP32 parameter declaration")
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        let mut name = None;
        let mut extent = None;
        let mut dimensions = Vec::new();
        while let Some((key, offset)) = next_key(
            &mut map,
            self.resources.bytes,
            self.resources.typed_context.is_some(),
        )? {
            match key.as_str() {
                "name" => {
                    if self.resources.required_parameter_names {
                        let missing = self
                            .resources
                            .program
                            .typed
                            .as_ref()
                            .unwrap()
                            .missing_entry_parameters()
                            .ok_or_else(|| {
                                A::Error::custom(
                                    "required entry parameter dependencies are unavailable",
                                )
                            })?;
                        if !missing.is_empty() {
                            let mut permitted = false;
                            for alias in missing {
                                let expected =
                                    serde_json::to_vec(&alias).map_err(A::Error::custom)?;
                                if value_prefix(&self.resources.bytes[offset.unwrap()..], &expected)
                                {
                                    permitted = true;
                                    break;
                                }
                            }
                            if !permitted {
                                return Err(A::Error::custom(
                                    "entry parameter must name a missing required physical alias",
                                ));
                            }
                        }
                    }
                    let value = map.next_value::<String>()?;
                    if self
                        .resources
                        .program
                        .typed
                        .as_ref()
                        .is_some_and(|program| {
                            program
                                .body
                                .parameters
                                .iter()
                                .any(|parameter| parameter.name == value)
                        })
                    {
                        return Err(A::Error::custom(
                            "parameter table identities must be unique",
                        ));
                    }
                    name = Some(value);
                }
                "shape" => {
                    // The wire grammar orders name before shape. A partial
                    // dimension is already a lower bound on its final extent;
                    // reject it before a closing delimiter becomes impossible.
                    let name = name
                        .as_ref()
                        .ok_or_else(|| A::Error::custom("parameter name must precede shape"))?;
                    if let Some(parameter) = self.resources.declarations.get(name) {
                        let expected =
                            serde_json::to_vec(&parameter.shape).map_err(A::Error::custom)?;
                        if !value_prefix(&self.resources.bytes[offset.unwrap()..], &expected) {
                            return Err(A::Error::custom(
                                "parameter alias shape differs from its declaration",
                            ));
                        }
                    }
                    let new = !self.resources.retained.contains(name)
                        && !self.resources.parameters.contains_key(name);
                    let shape = map.next_value_seed(Shape {
                        remaining: if new {
                            ACQUIRED_SCALARS - self.resources.scalars
                        } else {
                            usize::MAX
                        },
                    })?;
                    extent = Some(shape.0);
                    dimensions = shape.1;
                }
                _ => {
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }
        let name = name.ok_or_else(|| A::Error::custom("parameter name absent"))?;
        let extent = extent.ok_or_else(|| A::Error::custom("parameter shape absent"))?;
        if !self.resources.retained.contains(&name)
            && !self.resources.parameters.contains_key(&name)
        {
            self.resources.scalars += extent;
            self.resources.parameters.insert(name.clone(), extent);
        }
        if let Some(program) = &mut self.resources.program.typed {
            let parameter = TensorParameter {
                name,
                shape: dimensions,
                float32: true,
            };
            if program
                .body
                .parameters
                .iter()
                .any(|old| old.name == parameter.name)
            {
                return Err(A::Error::custom(
                    "parameter table identities must be unique",
                ));
            }
            self.resources
                .declarations
                .record(parameter.clone())
                .map_err(A::Error::custom)?;
            program.body.parameters.push(parameter);
        }
        self.resources.program.parameters += 1;
        Ok(())
    }
}

/// Index checks are monotone even for an unfinished decimal token. They apply
/// to the current program, not the cumulative node allowance across functions.
struct Index {
    extent: usize,
}
impl<'de> DeserializeSeed<'de> for Index {
    type Value = usize;
    fn deserialize<D: serde::Deserializer<'de>>(self, decoder: D) -> Result<usize, D::Error> {
        let value = usize::deserialize(decoder)?;
        if value >= self.extent {
            return Err(D::Error::custom(
                "numerical reference is outside its available extent",
            ));
        }
        Ok(value)
    }
}

struct Operation<'a> {
    program: &'a Program,
    raw_tokens: &'a BTreeSet<u32>,
    bytes: &'a [u8],
    operation_fields: Option<&'a BTreeMap<String, Vec<String>>>,
    signatures: &'a typed::Signatures,
    capture_prefix: bool,
    source_fields: Option<&'a serde_json::Map<String, Value>>,
    continuation: Option<typed::Continuation<'a>>,
    pending_collection: Option<&'a Cell<Option<rows::budget::Collection>>>,
}

struct ParsedOperation {
    operation: Option<TensorOperation>,
    following_comma: Option<usize>,
}

fn is_value_reference(field: &str) -> bool {
    matches!(
        field,
        "input" | "initial" | "left" | "right" | "condition" | "positive" | "negative"
    )
}

fn reference_extent(program: &Program, field: &str) -> Option<usize> {
    if is_value_reference(field) {
        return Some(program.operations);
    }
    match field {
        "argument" => program.arguments,
        "weight" => Some(program.parameters),
        _ => None,
    }
}

/// Whether the value following a complete JSON key can still name this ASCII
/// operation. Include unfinished BPE spellings and JSON Unicode escapes: waiting
/// for the closing quote would merely move the empty-mask failure to that quote.
fn operation_prefix(bytes: &[u8], name: &str) -> bool {
    operation_tag_tail(bytes, name).is_some()
}

struct OperationTagTail {
    opening_quote: bool,
    letters: usize,
    closing_quote: bool,
}

/// The same prefix relation also reports a necessary unconsumed name suffix.
/// A partially emitted Unicode escape may finish with digits alone, so its
/// current character is not charged as another future Letter.
fn operation_tag_tail(bytes: &[u8], name: &str) -> Option<OperationTagTail> {
    let tail = |opening_quote, letters, closing_quote| OperationTagTail {
        opening_quote,
        letters,
        closing_quote,
    };
    let bytes = bytes.trim_ascii_start();
    if bytes.is_empty() {
        return Some(tail(true, name.len(), true));
    }
    let Some(bytes) = bytes.strip_prefix(b":") else {
        return None;
    };
    let bytes = bytes.trim_ascii_start();
    if bytes.is_empty() {
        return Some(tail(true, name.len(), true));
    }
    let Some(mut bytes) = bytes.strip_prefix(b"\"") else {
        return None;
    };
    for (index, character) in name.bytes().enumerate() {
        if bytes.is_empty() {
            return Some(tail(false, name.len() - index, true));
        }
        if bytes[0] == b'\\' {
            let escaped = format!("\\u{character:04x}");
            let count = bytes.len().min(escaped.len());
            if !bytes[..count].eq_ignore_ascii_case(&escaped.as_bytes()[..count]) {
                return None;
            }
            if count < escaped.len() {
                return Some(tail(false, name.len() - index - 1, true));
            }
            bytes = &bytes[count..];
        } else {
            if bytes[0] != character {
                return None;
            }
            bytes = &bytes[1..];
        }
    }
    (bytes.is_empty() || bytes[0] == b'"').then(|| tail(false, 0, bytes.is_empty()))
}

impl<'de> Visitor<'de> for Operation<'_> {
    type Value = ParsedOperation;
    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("operation tag followed by available operands")
    }
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut tagged = false;
        let mut material = self.source_fields.cloned().unwrap_or_default();
        let mut last_value_offset = None;
        loop {
            let Some((key, offset)) =
                next_key(&mut map, self.bytes, self.operation_fields.is_some())?
            else {
                break;
            };
            last_value_offset = offset;
            let after_key = offset.map(|offset| &self.bytes[offset..]);
            if key == "operation" {
                if let Some(fields) = self.operation_fields {
                    let viable = fields.iter().any(|(name, required)| {
                        required
                            .iter()
                            .all(|field| reference_extent(self.program, field) != Some(0))
                            && operation_prefix(after_key.unwrap(), name)
                            && self.program.typed.as_ref().is_none_or(|program| {
                                let mut candidate = material.clone();
                                candidate.insert(key.clone(), Value::String(name.clone()));
                                program.possible(
                                    &candidate,
                                    None,
                                    self.signatures,
                                    self.continuation,
                                )
                            })
                    });
                    if !viable {
                        return Err(A::Error::custom(
                            "operation has no compatible mandatory operands",
                        ));
                    }
                }
                let tag = map.next_value::<String>()?;
                if tag == "matmul"
                    && self
                        .operation_fields
                        .is_none_or(|fields| !fields.contains_key(&tag))
                {
                    return Err(A::Error::custom(
                        "matmul requires the matrix-product language",
                    ));
                }
                if self.program.typed.is_some() {
                    material.insert(key, Value::String(tag));
                }
                tagged = true;
                continue;
            }
            if !tagged {
                return Err(A::Error::custom("operation tag must precede operands"));
            }
            let extent = reference_extent(self.program, &key);
            if let Some(program) = &self.program.typed {
                let choices = if key == "columns" {
                    if program.searches_completion() {
                        Some(program.column_range())
                    } else {
                        program.output_columns().map(|columns| columns..columns + 1)
                    }
                } else if key == "max_steps" && self.continuation.is_some() {
                    Some(1..program.body.max_context + 1)
                } else {
                    extent.map(|extent| 0..extent)
                };
                let value = if let Some(values) = choices {
                    let choice = map.next_value_seed(NumberChoice {
                        values,
                        extensions: (key == "columns" && program.searches_completion()).then(
                            || {
                                program
                                    .completion_widths(self.signatures)
                                    .into_iter()
                                    .collect()
                            },
                        ),
                        accepts: |value| {
                            (key == "columns"
                                && !program.searches_completion()
                                && self.continuation.is_none())
                                || program.number_possible(
                                    &material,
                                    &key,
                                    value,
                                    self.signatures,
                                    self.continuation,
                                )
                        },
                        bytes: self.bytes,
                    })?;
                    if choice.end == self.bytes.len() {
                        // The domain already admitted this unfinished decimal.
                        // Its temporary integer is not yet a selected operand.
                        continue;
                    }
                    Value::from(choice.value)
                } else if key == "arguments" || key == "indices" {
                    let collection = self
                        .pending_collection
                        .filter(|_| key == "indices")
                        .map(|pending| {
                            program
                                .array_minimum(&material, &key, self.continuation)
                                .map(|minimum| NumericCollection { pending, minimum })
                        })
                        .transpose()
                        .map_err(A::Error::custom)?;
                    map.next_value_seed(TypedIndices {
                        program,
                        material: &mut material,
                        field: key,
                        signatures: self.signatures,
                        bytes: self.bytes,
                        continuation: self.continuation,
                        collection,
                    })?;
                    continue;
                } else if key == "token_ids" {
                    serde_json::to_value(
                        map.next_value_seed(TokenIds {
                            alphabet: self.raw_tokens,
                            bytes: self.bytes,
                            required_length: program.output_columns(),
                            typed_completion: program.searches_completion().then_some((
                                program,
                                &material,
                                self.signatures,
                                self.continuation,
                            )),
                            collection: self
                                .pending_collection
                                .map(|pending| {
                                    program
                                        .array_minimum(&material, &key, self.continuation)
                                        .map(|minimum| NumericCollection { pending, minimum })
                                })
                                .transpose()
                                .map_err(A::Error::custom)?,
                        })?,
                    )
                    .map_err(A::Error::custom)?
                } else if key == "function" {
                    let tail = after_key.unwrap();
                    let known = self.signatures.keys().any(|name| {
                        let mut candidate = material.clone();
                        candidate.insert(key.clone(), Value::String(name.clone()));
                        operation_prefix(tail, name)
                            && program.possible(
                                &candidate,
                                None,
                                self.signatures,
                                self.continuation,
                            )
                    });
                    if !known {
                        return Err(A::Error::custom("callee has no compatible operands"));
                    }
                    Value::String(map.next_value::<String>()?)
                } else {
                    map.next_value::<Value>()?
                };
                material.insert(key, value);
                if !program.possible(&material, None, self.signatures, self.continuation) {
                    return Err(A::Error::custom(
                        "operands have no compatible operation completion",
                    ));
                }
            } else if let Some(extent) = extent {
                map.next_value_seed(Index { extent })?;
            } else if key == "arguments" {
                map.next_value_seed(Indices {
                    extent: self.program.operations,
                })?;
            } else if key == "token_ids" {
                map.next_value_seed(TokenIds {
                    alphabet: self.raw_tokens,
                    bytes: self.bytes,
                    required_length: None,
                    typed_completion: None,
                    collection: None,
                })?;
            } else {
                map.next_value::<IgnoredAny>()?;
            }
        }
        let output_slot = self
            .program
            .typed
            .as_ref()
            .is_some_and(typed::Program::is_output_slot);
        let mut following_comma = None;
        if output_slot || self.capture_prefix {
            // The map is complete. Locate its final value in the original
            // bytes so even a trailing comma without a next operation fails.
            // RawValue only finds the delimiter; operand inference above owns
            // the semantics, including unfinished numeric and array prefixes.
            if let Some(offset) = last_value_offset {
                let tail = self.bytes[offset..].trim_ascii_start();
                let tail = tail.strip_prefix(b":").unwrap().trim_ascii_start();
                let mut decoder = serde_json::Deserializer::from_slice(tail);
                let raw = <&serde_json::value::RawValue>::deserialize(&mut decoder)
                    .map_err(A::Error::custom)?;
                let end =
                    raw.get().as_bytes().as_ptr_range().end as usize - self.bytes.as_ptr() as usize;
                following_comma = self.bytes[end..]
                    .trim_ascii_start()
                    .strip_prefix(b"}")
                    .map(<[u8]>::trim_ascii_start)
                    .filter(|rest| rest.starts_with(b","))
                    .map(|rest| self.bytes.len() - rest.len() + 1);
            }
        }
        if output_slot && following_comma.is_some() {
            return Err(A::Error::custom("no operation may follow the output slot"));
        }
        let operation = if self.program.typed.is_some() {
            serde_json::from_value(Value::Object(material))
                .map(Some)
                .map_err(A::Error::custom)?
        } else {
            None
        };
        Ok(ParsedOperation {
            operation,
            following_comma,
        })
    }
}

struct ChosenNumber {
    value: usize,
    end: usize,
    decimal_tail: usize,
}
struct NumberChoice<'a, F> {
    values: Range<usize>,
    extensions: Option<Vec<usize>>,
    accepts: F,
    bytes: &'a [u8],
}
impl<F: Fn(usize) -> bool> NumberChoice<'_, F> {
    fn permits_prefix(&self, spelling: &str) -> bool {
        self.prefix_choice(spelling).is_some()
    }

    fn prefix_choice(&self, spelling: &str) -> Option<usize> {
        if let Some(widths) = &self.extensions {
            // ABI/frontier widths are distinct structural classes. Any other
            // width can only feed column-preserving operations or a gather,
            // so the current decimal represents that class.
            return widths
                .iter()
                .copied()
                .chain(spelling.parse::<usize>())
                .find(|&value| {
                    self.values.contains(&value)
                        && value.to_string().starts_with(spelling)
                        && (self.accepts)(value)
                });
        }
        if spelling.is_empty() {
            return self.values.clone().find(|&value| (self.accepts)(value));
        }
        let mut start = spelling.parse::<usize>().ok()?;
        if start == 0 {
            // JSON integers cannot extend a leading zero.
            return (self.values.contains(&0) && (self.accepts)(0)).then_some(0);
        }

        // For example, 12 can match 12, then 120..130, then 1200..1300.
        let mut end = start.saturating_add(1);
        while start < self.values.end {
            let mut matching = start.max(self.values.start)..end.min(self.values.end);
            if let Some(value) = matching.find(|&value| (self.accepts)(value)) {
                return Some(value);
            }
            start = start.checked_mul(10)?;
            end = end.saturating_mul(10);
        }
        None
    }
}
impl<'de, F: Fn(usize) -> bool> DeserializeSeed<'de> for NumberChoice<'_, F> {
    type Value = ChosenNumber;
    fn deserialize<D: serde::Deserializer<'de>>(self, decoder: D) -> Result<Self::Value, D::Error> {
        let raw = <&'de serde_json::value::RawValue>::deserialize(decoder)?;
        let spelling = raw.get();
        let end = spelling.as_bytes().as_ptr_range().end as usize - self.bytes.as_ptr() as usize;
        let value = spelling.parse::<usize>().map_err(D::Error::custom)?;
        let decimal_tail = if end == self.bytes.len() {
            // Only unfinished decimals need a search for compatible extensions.
            self.prefix_choice(spelling)
                .map(|extension| extension.to_string().len().saturating_sub(spelling.len()))
        } else {
            (self.values.contains(&value) && (self.accepts)(value)).then_some(0)
        }
        .ok_or_else(|| D::Error::custom("reference has no compatible decimal continuation"))?;
        Ok(ChosenNumber {
            value,
            end,
            decimal_tail,
        })
    }
}

#[derive(Clone, Copy)]
struct NumericCollection<'a> {
    pending: &'a Cell<Option<rows::budget::Collection>>,
    minimum: usize,
}

impl NumericCollection<'_> {
    fn start(self) {
        self.pending.set(Some(rows::budget::Collection {
            minimum: self.minimum,
            present: 0,
            leading_comma: false,
            decimal_tail: 0,
        }));
    }

    fn number(self, present: usize, tail: &[u8], decimal_tail: usize) {
        let comma = tail.trim_ascii_start().starts_with(b",");
        self.pending.set(Some(rows::budget::Collection {
            minimum: self.minimum.max(present + usize::from(comma)),
            present,
            leading_comma: !comma,
            decimal_tail,
        }));
    }

    fn finish(self) {
        self.pending.set(None);
    }
}

struct TypedIndices<'a> {
    program: &'a typed::Program,
    material: &'a mut serde_json::Map<String, Value>,
    field: String,
    signatures: &'a typed::Signatures,
    bytes: &'a [u8],
    continuation: Option<typed::Continuation<'a>>,
    collection: Option<NumericCollection<'a>>,
}
impl<'de> DeserializeSeed<'de> for TypedIndices<'_> {
    type Value = ();
    fn deserialize<D: serde::Deserializer<'de>>(self, decoder: D) -> Result<Self::Value, D::Error> {
        decoder.deserialize_seq(self)
    }
}
impl<'de> Visitor<'de> for TypedIndices<'_> {
    type Value = ();
    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("compatible numeric operands")
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<Self::Value, A::Error> {
        let mut values = Vec::new();
        let gather_capacity = if self.field == "indices" {
            self.program
                .flat_gather_capacity(self.material, self.signatures, self.continuation)
        } else {
            None
        };
        let domain = |prefix: &[usize]| {
            if gather_capacity.is_some_and(|capacity| prefix.len() >= capacity) {
                return 0..0;
            }
            self.program.array_range(self.material, &self.field, prefix)
        };
        let accepts = |prefix: &[usize], value| {
            gather_capacity.is_some()
                || self.program.array_number_possible(
                    self.material,
                    &self.field,
                    prefix,
                    value,
                    self.signatures,
                    self.continuation,
                )
        };
        if let Some(collection) = self.collection {
            collection.start();
        }
        loop {
            let Some(value) = sequence.next_element_seed(NumberChoice {
                extensions: None,
                values: domain(&values),
                accepts: |value| accepts(&values, value),
                bytes: self.bytes,
            })?
            else {
                break;
            };
            values.push(value.value);
            if let Some(collection) = self.collection {
                collection.number(values.len(), &self.bytes[value.end..], value.decimal_tail);
            }
            // Once all slots are filled, a comma cannot be accepted merely
            // because its next element has not arrived in this byte token yet.
            if self.bytes[value.end..].trim_ascii_start().starts_with(b",")
                && !domain(&values).any(|value| accepts(&values, value))
            {
                return Err(A::Error::custom(
                    "operand array has no compatible next slot",
                ));
            }
        }
        self.material.insert(self.field, Value::from(values));
        if !self
            .program
            .possible(self.material, None, self.signatures, self.continuation)
        {
            return Err(A::Error::custom(
                "operand array cannot complete this operation",
            ));
        }
        if let Some(collection) = self.collection {
            collection.finish();
        }
        Ok(())
    }
}

struct Indices {
    extent: usize,
}

struct TokenIds<'a> {
    alphabet: &'a BTreeSet<u32>,
    bytes: &'a [u8],
    required_length: Option<usize>,
    collection: Option<NumericCollection<'a>>,
    typed_completion: Option<(
        &'a typed::Program,
        &'a serde_json::Map<String, Value>,
        &'a typed::Signatures,
        Option<typed::Continuation<'a>>,
    )>,
}

impl TokenIds<'_> {
    fn permits_prefix(&self, values: &[u32]) -> bool {
        let Some((program, material, signatures, continuation)) = self.typed_completion else {
            return true;
        };
        let mut candidate = material.clone();
        candidate.insert("token_ids".into(), json!(values));
        program.possible(&candidate, Some("token_ids"), signatures, continuation)
    }
}
impl<'de> DeserializeSeed<'de> for TokenIds<'_> {
    type Value = Vec<u32>;
    fn deserialize<D: serde::Deserializer<'de>>(self, decoder: D) -> Result<Self::Value, D::Error> {
        decoder.deserialize_seq(self)
    }
}
impl<'de> Visitor<'de> for TokenIds<'_> {
    type Value = Vec<u32>;
    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("distinct IDs from the declared raw-token alphabet")
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<Self::Value, A::Error> {
        let mut seen = BTreeSet::new();
        let mut values = Vec::new();
        if let Some(collection) = self.collection {
            collection.start();
        }
        if !self.permits_prefix(&values) {
            return Err(A::Error::custom("raw-token array has no typed completion"));
        }
        while let Some(raw) = sequence.next_element::<&'de serde_json::value::RawValue>()? {
            if self
                .required_length
                .is_some_and(|length| values.len() >= length)
            {
                return Err(A::Error::custom("token array exceeds the output width"));
            }
            let spelling = raw.get();
            // The borrowed RawValue identifies the exact source slice. At EOF
            // a decimal may still extend across BPE tokens (e.g. "1" -> "15").
            // Once a delimiter follows it, membership/uniqueness are final.
            if spelling.as_bytes().as_ptr_range().end == self.bytes.as_ptr_range().end {
                let extension = self
                    .alphabet
                    .iter()
                    .copied()
                    .find(|id| {
                        if seen.contains(id) || !id.to_string().starts_with(spelling) {
                            return false;
                        }
                        if self.typed_completion.is_none() {
                            return true;
                        }
                        let mut next = values.clone();
                        next.push(*id);
                        self.permits_prefix(&next)
                    })
                    .ok_or_else(|| {
                        A::Error::custom("no unused raw-token ID extends this decimal prefix")
                    })?;
                if let Some(collection) = self.collection {
                    collection.number(
                        values.len() + 1,
                        &[],
                        extension.to_string().len().saturating_sub(spelling.len()),
                    );
                }
                continue;
            }
            let token = spelling.parse::<u32>().map_err(A::Error::custom)?;
            values.push(token);
            if !self.alphabet.contains(&token) || !seen.insert(token) {
                return Err(A::Error::custom(
                    "token indicator must name a distinct raw-alphabet ID",
                ));
            }
            if !self.permits_prefix(&values) {
                return Err(A::Error::custom("raw-token prefix has no typed completion"));
            }
            let end =
                spelling.as_bytes().as_ptr_range().end as usize - self.bytes.as_ptr() as usize;
            if let Some(collection) = self.collection {
                collection.number(values.len(), &self.bytes[end..], 0);
            }
            if self.typed_completion.is_some()
                && self.bytes[end..].trim_ascii_start().starts_with(b",")
                && !self
                    .alphabet
                    .iter()
                    .filter(|id| !seen.contains(*id))
                    .any(|id| {
                        let mut next = values.clone();
                        next.push(*id);
                        self.permits_prefix(&next)
                    })
            {
                return Err(A::Error::custom("raw-token array has no typed next slot"));
            }
            if self.required_length == Some(values.len())
                && self.bytes[end..].trim_ascii_start().starts_with(b",")
            {
                return Err(A::Error::custom("token array has no remaining output slot"));
            }
        }
        if self
            .required_length
            .is_some_and(|length| values.len() != length)
        {
            return Err(A::Error::custom("token array must match the output width"));
        }
        if let Some(collection) = self.collection {
            collection.finish();
        }
        Ok(values)
    }
}
impl<'de> DeserializeSeed<'de> for Indices {
    type Value = ();
    fn deserialize<D: serde::Deserializer<'de>>(self, decoder: D) -> Result<(), D::Error> {
        decoder.deserialize_seq(self)
    }
}
impl<'de> Visitor<'de> for Indices {
    type Value = ();
    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("preceding numerical value references")
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<(), A::Error> {
        while sequence
            .next_element_seed(Index {
                extent: self.extent,
            })?
            .is_some()
        {}
        Ok(())
    }
}

struct Shape {
    remaining: usize,
}
impl<'de> DeserializeSeed<'de> for Shape {
    type Value = (usize, Vec<usize>);
    fn deserialize<D: serde::Deserializer<'de>>(self, decoder: D) -> Result<Self::Value, D::Error> {
        decoder.deserialize_seq(self)
    }
}
impl<'de> Visitor<'de> for Shape {
    type Value = (usize, Vec<usize>);
    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("bounded parameter dimensions")
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<Self::Value, A::Error> {
        let mut extent = 1usize;
        let mut dimensions = Vec::new();
        while let Some(dimension) = sequence.next_element::<usize>()? {
            dimensions.push(dimension);
            extent = extent
                .checked_mul(dimension)
                .filter(|&value| value > 0 && value <= self.remaining)
                .ok_or_else(|| A::Error::custom("acquired scalar budget exceeded"))?;
        }
        Ok((extent, dimensions))
    }
}
