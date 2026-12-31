//! Rule indexing and SCC metadata shared by CPU and GPU Why-Provenance engines.

use std::collections::HashMap;

use xlog_logic::ast::Rule;

/// Source rule retained for on-demand targeted Why-Provenance explanation.
#[derive(Debug, Clone)]
pub struct ProvenanceRule {
    /// Zero-based rule index in the normalized program.
    pub index: usize,
    /// Original normalized AST rule.
    pub rule: Rule,
    /// Formatted rule string for human/machine explanation.
    pub rule_text: String,
}

/// Rules with a common head predicate share its strongly connected component (SCC).
#[derive(Debug, Clone, Default)]
pub struct ProvenanceHead {
    /// Derivation rules whose head predicate matches the map key.
    pub rules: Vec<ProvenanceRule>,
    /// Strongly connected component identifier when assigned.
    pub component: Option<usize>,
}

/// Index normalized derivation rules by head predicate and attach SCC component IDs.
pub fn index_provenance_rules<'a>(
    rules: impl Iterator<Item = &'a Rule>,
    components: &[Vec<String>],
) -> HashMap<String, ProvenanceHead> {
    let mut heads: HashMap<String, ProvenanceHead> = HashMap::new();
    for (index, rule) in rules.enumerate() {
        heads
            .entry(rule.head.predicate.clone())
            .or_default()
            .rules
            .push(ProvenanceRule {
                index,
                rule: rule.clone(),
                rule_text: format_rule_text(rule),
            });
    }
    for (id, members) in components.iter().enumerate() {
        for name in members {
            if let Some(head) = heads.get_mut(name) {
                head.component = Some(id);
            }
        }
    }
    heads
}

/// Format an AST rule in readable Datalog syntax.
pub fn format_rule_text(rule: &Rule) -> String {
    let head = xlog_logic::format_atom(&rule.head);
    if rule.body.is_empty() {
        format!("{head}.")
    } else {
        // `format_constraint_body` already emits the leading `:- ` and trailing `.`.
        format!("{head} {}", xlog_logic::format_constraint_body(&rule.body))
    }
}
