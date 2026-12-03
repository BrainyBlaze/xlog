#pragma once

#include <stdint.h>

#include "semantic_program.cuh"

namespace semantic_rule_action {

enum class PrefixWorkEvent { TableSlot, Category };
// Standalone structural callers do not own an execution accumulator. Resident
// production prefix callers always supply the original thread-local charge.
struct UnaccountedPrefixWork {
    __device__ void operator()(PrefixWorkEvent) const {}
};

// NULL and intrinsic fields retain their meaning. Context-specific rows are
// namespaced by original occurrence; external support cannot grant foreign rows.
template <typename Charge = UnaccountedPrefixWork>
__device__ bool context_category(const uint64_t* books, uint32_t field,
                                uint32_t category, Charge charge = {}) {
    if (!category) return true;
    const uint32_t range = field == 2 ? 0 : ((field >= 3 && field <= 10) || (field >= 12 && field <= 16)) ? 1 :
                           field == 11 ? 2 : field == 17 ? 3 : UINT32_MAX;
    if (range == UINT32_MAX) return true;
    charge(PrefixWorkEvent::TableSlot);
    if (category >= books[2 * range + 1]) return false;
    const uint32_t width = range == 0 ? 10 : range == 1 ? 6 : range == 2 ? 3 : 18;
    const auto* row = books + books[2 * range] + uint64_t(category) * width;
    uint32_t role = UINT32_MAX;
    uint64_t relative = 0;
    uint64_t local_cap = 0;
    if (range == 0 &&
        (row[1] == UINT64_MAX - 1 || row[1] == UINT64_MAX - 2 ||
         row[1] == UINT64_MAX - 3 || row[1] == UINT64_MAX)) {
        role = row[1] == UINT64_MAX - 1 ? 0
             : row[1] == UINT64_MAX - 2 ? 1
             : row[1] == UINT64_MAX - 3 ? 5 : 6;
        relative = row[0];
        local_cap = role < 5 ? books[65 + role] : (role == 5 ? books[73] : books[74]);
        for (uint32_t i = 2; i < 10; ++i) {
            charge(PrefixWorkEvent::TableSlot);
            if (row[i]) { role = UINT32_MAX; break; }
        }
    } else if (range == 1 && !row[0] && !row[1] && !row[2] &&
               row[3] >= 1 && row[3] <= 4 && !row[5]) {
        role = row[3] == 3 ? 2
             : row[3] == 4 ? 3
             : row[3] == 1 ? 7 : 8;
        relative = row[4];
        local_cap = role < 5 ? books[65 + role] : (role == 7 ? books[74] : books[75]);
    } else if (range == 1 && !row[0] && !row[1] && !row[2] && row[3] == 5 && !row[5]) {
        charge(PrefixWorkEvent::TableSlot);
        if (field != 3 || category < books[71] || category >= books[3]) return false;
        const uint64_t local_count = books[72];
        if (local_count == 0) return false;
        if (local_count == 2) return row[4] == 1 || row[4] == 32769;
        return row[4] >= 1 && row[4] <= local_count;
    } else if (range == 3 && row[0] == UINT64_MAX) {
        role = 4; relative = row[1]; local_cap = books[69];
        for (uint32_t i = 2; i < 18; ++i) {
            charge(PrefixWorkEvent::TableSlot);
            if (row[i]) { role = UINT32_MAX; break; }
        }
    }
    charge(PrefixWorkEvent::TableSlot);
    if (role != UINT32_MAX) {
        if (relative >= local_cap) return false;
        return !books[40] ||
            (category >= books[44 + 2 * range] && category < books[45 + 2 * range]);
    }
    charge(PrefixWorkEvent::TableSlot);
    return category >= books[29 + 2 * range] && category < books[30 + 2 * range];
}

template<class Charge>
__device__ bool block_leaf(const uint64_t* books,uint32_t category,
        const semantic_program::Bank& bank,Charge charge) {
    if(!category || category>=books[7] || !context_category(books,17,category,charge))return false;
    const auto* row=books+books[6]+uint64_t(category)*18;
    charge(PrefixWorkEvent::TableSlot);
    if(row[0]!=UINT64_MAX || row[1]>=bank.image.leaf_count-bank.image.local_leaf_begin)return false;
    for(uint32_t i=2;i<18;++i) { charge(PrefixWorkEvent::TableSlot);if(row[i])return false; }
    const auto* leaf=bank.image.leaves+(bank.image.local_leaf_begin+row[1])*4;
    charge(PrefixWorkEvent::TableSlot);
    return leaf[0]==2 && leaf[1]>=bank.image.local_block_begin && leaf[1]<bank.image.block_count;
}
template<class Component,class Charge>
__device__ bool block_prefix_completes(const uint64_t* books,const Component* components,
        const uint8_t* support,uint32_t start,const uint32_t choices[18],uint32_t field,
        uint32_t category,const semantic_program::Bank& bank,Charge charge) {
    const auto& component=components[start+17];
    for(uint32_t value=1;value<component.cardinality;++value) {
        charge(PrefixWorkEvent::Category);
        if(support[component.offset+value] &&
           (field<17 || value==category) && block_leaf(books,value,bank,charge))return true;
    }
    return false;
}

// Structural descriptors occupy disjoint, typed ranges after the ordinary
// graph descriptors. No ordinary value or statement target decodes as a rule.
template <typename Charge = UnaccountedPrefixWork>
__device__ bool head_predicate(const uint64_t* books, uint32_t category,
                               const semantic_program::Bank& bank,
                               uint32_t* predicate, uint32_t* arity,
                               Charge charge = {}) {
    charge(PrefixWorkEvent::Category);
    if (!books || !predicate || !arity || !category || category >= books[1] ||
        !context_category(books, 2, category, charge)) return false;
    const uint64_t* row = books + books[0] + 10 * uint64_t(category);
    if ((charge(PrefixWorkEvent::TableSlot), row[1] != UINT64_MAX) ||
        (charge(PrefixWorkEvent::TableSlot), row[0] >= bank.predicate_count)) return false;
    charge(PrefixWorkEvent::TableSlot);
    const uint32_t declared_arity = semantic_program::bank_predicate_arity(bank, uint32_t(row[0]));
    if (declared_arity < 1 || declared_arity > 2) return false;
    for (uint32_t index = 2; index < 10; ++index) {
        charge(PrefixWorkEvent::TableSlot);
        if (row[index]) return false;
    }
    *predicate = uint32_t(row[0]);
    *arity = declared_arity;
    return true;
}

template <typename Charge = UnaccountedPrefixWork>
__device__ bool operand(const uint64_t* books, uint32_t category,
                        uint32_t kind, uint32_t bound, uint32_t* value,
                        Charge charge = {}) {
    charge(PrefixWorkEvent::Category);
    if (!books || !value || !category || category >= books[3] ||
        !context_category(books, 3, category, charge)) return false;
    const uint64_t* row = books + books[2] + 6 * uint64_t(category);
    if ((charge(PrefixWorkEvent::TableSlot), row[0]) ||
        (charge(PrefixWorkEvent::TableSlot), row[1]) ||
        (charge(PrefixWorkEvent::TableSlot), row[2]) ||
        (charge(PrefixWorkEvent::TableSlot), row[3] != kind) ||
        (charge(PrefixWorkEvent::TableSlot), row[4] >= bound) ||
        (charge(PrefixWorkEvent::TableSlot), row[5])) return false;
    *value = uint32_t(row[4]);
    return true;
}

template <typename Charge = UnaccountedPrefixWork>
__device__ bool body_predicate(const uint64_t* books, uint32_t category,
                               const semantic_program::Bank& bank,
                               uint32_t* predicate, uint32_t* arity,
                               Charge charge = {}) {
    charge(PrefixWorkEvent::Category);
    if (!books || !predicate || !arity || !category || category >= books[3] ||
        !context_category(books, 3, category, charge)) return false;
    const uint64_t* row = books + books[2] + 6 * uint64_t(category);
    if ((charge(PrefixWorkEvent::TableSlot), row[0]) ||
        (charge(PrefixWorkEvent::TableSlot), row[1]) ||
        (charge(PrefixWorkEvent::TableSlot), row[2]) ||
        (charge(PrefixWorkEvent::TableSlot), row[3] != 1) ||
        (charge(PrefixWorkEvent::TableSlot), row[4] >= bank.predicate_count)) return false;
    charge(PrefixWorkEvent::TableSlot);
    const uint32_t declared_arity = semantic_program::bank_predicate_arity(bank, uint32_t(row[4]));
    if ((charge(PrefixWorkEvent::TableSlot), row[5]) ||
        declared_arity < 1 || declared_arity > 2) return false;
    *predicate = uint32_t(row[4]);
    *arity = declared_arity;
    return true;
}

template <typename Charge = UnaccountedPrefixWork>
__device__ bool variable(const uint64_t* books, uint32_t category,
                         uint32_t* index, Charge charge = {}) {
    return operand(books, category, 2, 4, index, charge);
}

template <typename Charge = UnaccountedPrefixWork>
__device__ bool decode(const uint64_t* books, const uint32_t choices[18],
                       const semantic_program::Bank& bank,
                       semantic_program::Rule* rule,
                       Charge charge = {}) {
    charge(PrefixWorkEvent::Category);
    if (!books || !choices || !rule || !bank.predicate_count || choices[0] != 1 ||
        choices[1] != 2) return false;
    for (uint32_t field = 11; field < 17; ++field) {
        charge(PrefixWorkEvent::TableSlot);
        charge(PrefixWorkEvent::Category);
        if (choices[field]) return false;
    }
    if(!block_leaf(books,choices[17],bank,charge))return false;
    semantic_program::Rule decoded{};
    decoded.body_count = 2;
    if (!head_predicate(books, choices[2], bank,
                        &decoded.head.predicate, &decoded.head.arity, charge) ||
        !body_predicate(books, choices[3], bank,
                        &decoded.body[0].predicate, &decoded.body[0].arity, charge) ||
        !body_predicate(books, choices[4], bank,
                        &decoded.body[1].predicate, &decoded.body[1].arity, charge)) return false;
    for (uint32_t atom_index = 0; atom_index < 3; ++atom_index) {
        charge(PrefixWorkEvent::TableSlot);
        auto& atom = atom_index ? decoded.body[atom_index - 1] : decoded.head;
        for (uint32_t argument = 0; argument < 2; ++argument) {
            charge(PrefixWorkEvent::TableSlot);
            const uint32_t field = 5 + 2 * atom_index + argument;
            if (argument < atom.arity) {
                if (!variable(books, choices[field], &atom.terms[argument].value, charge)) return false;
            } else if ((charge(PrefixWorkEvent::Category), choices[field])) return false;
        }
    }
    if (!(charge(PrefixWorkEvent::Category), semantic_program::valid_rule(decoded, bank))) return false;
    charge(PrefixWorkEvent::TableSlot);
    *rule = decoded;
    return true;
}

// The bound bank supplies arities for this generated-only recipe. Authored
// constants and three-body rules always retain their complete typed encoding.
__device__ bool receipt_words(const semantic_program::Bank& bank,
                              const semantic_program::Rule& rule,
                              uint64_t words[10]) {
    if (!words || rule.body_count != 2 || !semantic_program::valid_rule(rule, bank)) return false;
    for (uint32_t atom_index = 0; atom_index < 3; ++atom_index) {
        const auto& atom = atom_index ? rule.body[atom_index - 1] : rule.head;
        for (uint32_t argument = 0; argument < atom.arity; ++argument)
            if (atom.terms[argument].kind != 0 || atom.terms[argument].value >= 4) return false;
    }
    words[0] = rule.head.predicate;
    words[1] = rule.body[0].predicate;
    words[2] = rule.body[1].predicate;
    words[3] = rule.body_count;
    for (uint32_t argument = 0; argument < 2; ++argument) {
        words[4 + argument] = rule.head.terms[argument].value;
        words[6 + argument] = rule.body[0].terms[argument].value;
        words[8 + argument] = rule.body[1].terms[argument].value;
    }
    return true;
}

template <typename Component, typename Charge = UnaccountedPrefixWork>
__device__ bool prefix_completes(const uint64_t* books,
                                 const Component* components,
                                 const uint8_t* support, uint32_t start,
                                 const uint32_t choices[18], uint32_t field,
                                 uint32_t category, const semantic_program::Bank& bank,
                                 Charge charge = {}) {
    charge(PrefixWorkEvent::Category);
    const uint32_t predicate_count = bank.predicate_count;
    if (!books || !components || !support || !choices || !predicate_count ||
        field < 1 || field >= 18 || books[1] <= uint64_t(predicate_count) ||
        books[3] <= uint64_t(predicate_count) + 4 ||
        (field == 1 ? category != 2 : choices[1] != 2)) return false;
    charge(PrefixWorkEvent::TableSlot);
    const uint32_t head_end = uint32_t(books[40] ? books[45] : books[53]);
    charge(PrefixWorkEvent::TableSlot);
    const uint32_t body_end = uint32_t(books[40] ? books[47] : books[55]);
    const uint32_t shared_predicates = uint32_t(books[76]);
    if (shared_predicates < predicate_count || head_end < shared_predicates ||
        body_end < shared_predicates + 4) return false;
    const uint32_t head_start = head_end - shared_predicates;
    const uint32_t variable_start = body_end - 4;
    const uint32_t body_start = variable_start - shared_predicates;
    auto admitted = [&](uint32_t position, uint32_t candidate) {
        charge(PrefixWorkEvent::Category);
        charge(PrefixWorkEvent::TableSlot);
        const Component component = components[start + position];
        return candidate < component.cardinality &&
               context_category(books, position, candidate, charge) &&
               support[component.offset + candidate] &&
               (position > field ||
                candidate == (position == field ? category : choices[position]));
    };
    for (uint32_t position = 11; position < 17; ++position)
        if (!admitted(position, 0)) return false;
    if(!block_prefix_completes(books,components,support,start,choices,field,category,bank,charge))return false;
    uint32_t arities[3] = {};
    for (uint32_t position = 2; position <= 4; ++position) {
        charge(PrefixWorkEvent::TableSlot);
        if (position <= field) {
            const uint32_t fixed = position == field ? category : choices[position];
            const uint32_t begin = position == 2 ? head_start : body_start;
            uint32_t decoded = UINT32_MAX;
            uint32_t arity = 0;
            charge(PrefixWorkEvent::Category);
            if (fixed < begin || fixed - begin >= predicate_count ||
                !admitted(position, fixed) ||
                !(position == 2 ? head_predicate(books, fixed, bank, &decoded, &arity, charge)
                                 : body_predicate(books, fixed, bank, &decoded, &arity, charge)) ||
                decoded != fixed - begin) return false;
            arities[position - 2] = 1U << arity;
            continue;
        }
        for (uint32_t predicate = 0; predicate < predicate_count; ++predicate) {
            charge(PrefixWorkEvent::TableSlot);
            const uint32_t candidate = (position == 2 ? head_start : body_start) + predicate;
            uint32_t decoded = UINT32_MAX;
            uint32_t arity = 0;
            if (admitted(position, candidate) &&
                (position == 2 ? head_predicate(books, candidate, bank, &decoded, &arity, charge)
                               : body_predicate(books, candidate, bank, &decoded, &arity, charge)) &&
                decoded == predicate) {
                arities[position - 2] |= 1U << arity;
                if (arities[position - 2] == 6) break;
            }
        }
        if (!arities[position - 2]) return false;
    }
    auto available_variable = [&](uint32_t position, uint32_t index) {
        charge(PrefixWorkEvent::Category);
        const uint32_t candidate = variable_start + index;
        uint32_t decoded = UINT32_MAX;
        return admitted(position, candidate) && variable(books, candidate, &decoded, charge) &&
               decoded == index;
    };
    // Each bit names the set of variables in one possible atom. Inactive unary
    // arguments admit only NULL and contribute no variable to range restriction.
    uint32_t atom_variables[3] = {};
    for (uint32_t atom = 0; atom < 3; ++atom) {
        charge(PrefixWorkEvent::TableSlot);
        const uint32_t first_position = 5 + 2 * atom;
        const bool null_second = (arities[atom] & 2) && admitted(first_position + 1, 0);
        uint32_t first_variables = 0, second_variables = 0;
        for (uint32_t index = 0; index < 4; ++index) {
            charge(PrefixWorkEvent::TableSlot);
            if (available_variable(first_position, index)) first_variables |= 1U << index;
            if ((arities[atom] & 4) && available_variable(first_position + 1, index))
                second_variables |= 1U << index;
        }
        for (uint32_t first = 0; first < 4; ++first) {
            charge(PrefixWorkEvent::TableSlot);
            if (!(first_variables & (1U << first))) continue;
            if (null_second) atom_variables[atom] |= 1U << (1U << first);
            for (uint32_t second = 0; second < 4; ++second) {
                charge(PrefixWorkEvent::TableSlot);
                if (second_variables & (1U << second))
                    atom_variables[atom] |= 1U << ((1U << first) | (1U << second));
            }
        }
        if (!atom_variables[atom]) return false;
    }
    uint32_t coverings = 0;
    for (uint32_t left = 1; left < 16; ++left) {
        charge(PrefixWorkEvent::TableSlot);
        charge(PrefixWorkEvent::Category);
        if (!(atom_variables[1] & (1U << left))) continue;
        for (uint32_t right = 1; right < 16; ++right) {
            charge(PrefixWorkEvent::TableSlot);
            charge(PrefixWorkEvent::Category);
            if (atom_variables[2] & (1U << right)) coverings |= 1U << (left | right);
        }
    }
    for (uint32_t covered = 1; covered < 16; ++covered) {
        charge(PrefixWorkEvent::TableSlot);
        charge(PrefixWorkEvent::Category);
        if (!(coverings & (1U << covered))) continue;
        for (uint32_t required = 1; required < 16; ++required) {
            charge(PrefixWorkEvent::TableSlot);
            charge(PrefixWorkEvent::Category);
            if ((atom_variables[0] & (1U << required)) && (covered & required) == required)
                return true;
        }
    }
    return false;
}

// The immutable bank supplies complete original category tuples. A prefix is
// legal only when a whole member of that bank survives the original product
// support, including all future fields. This same test serves draw and backward.
template <typename Component, typename Charge = UnaccountedPrefixWork>
__device__ bool library_prefix_completes(const uint64_t* books,
                                        const Component* components,
                                        const uint8_t* support,uint32_t start,
                                        const uint32_t choices[18],uint32_t field,
                                        uint32_t category,const uint64_t* tuples,
                                        uint32_t count,const semantic_program::Bank& bank,Charge charge = {}) {
    if (!books || !components || !support || !choices || !tuples || !count ||
        count > 64 || field < 1 || field >= 18) return false;
    if(!block_prefix_completes(books,components,support,start,choices,field,category,bank,charge))return false;
    for (uint32_t member = 0; member < count; ++member) {
        bool admitted = true;
        for (uint32_t position = 0; position < 17; ++position) {
            charge(PrefixWorkEvent::TableSlot);
            const uint64_t encoded = tuples[uint64_t(member) * 18 + position];
            charge(PrefixWorkEvent::Category);
            if (encoded > UINT32_MAX) { admitted = false; break; }
            const uint32_t candidate = uint32_t(encoded);
            charge(PrefixWorkEvent::TableSlot);
            const Component component = components[start + position];
            if (candidate >= component.cardinality ||
                !context_category(books,position,candidate,charge) ||
                (charge(PrefixWorkEvent::TableSlot), !support[component.offset + candidate]) ||
                (position <= field && candidate !=
                    (position == field ? category : choices[position]))) {
                admitted = false; break;
            }
        }
        if (admitted) return true;
    }
    return false;
}

template <typename Charge = UnaccountedPrefixWork>
__device__ bool library_member(const uint64_t* books,const uint32_t choices[18],
                              const semantic_program::Bank& bank,
                              const uint64_t* rules,const uint64_t* tuples,
                              uint32_t count,uint32_t* index,
                              semantic_program::Rule* rule,Charge charge = {}) {
    if (!rules || !tuples || !count || count > 64 || !index || !rule) return false;
    semantic_program::Rule decoded{};
    if (!decode(books,choices,bank,&decoded,charge)) return false;
    for (uint32_t member = 0; member < count; ++member) {
        bool equal = true;
        for (uint32_t field = 0; field < 17; ++field) {
            charge(PrefixWorkEvent::TableSlot);
            equal &= tuples[uint64_t(member) * 18 + field] == choices[field];
        }
        if (!equal) continue;
        for (uint32_t word = 0; word < semantic_program::kRuleWords; ++word)
            charge(PrefixWorkEvent::TableSlot);
        const auto original = semantic_program::rule_words(
            rules + semantic_program::kRuleWords * uint64_t(member));
        const auto* left = reinterpret_cast<const uint32_t*>(&original);
        const auto* right = reinterpret_cast<const uint32_t*>(&decoded);
        for (uint32_t word = 0; word < sizeof(original) / sizeof(uint32_t); ++word) {
            charge(PrefixWorkEvent::TableSlot);
            if (left[word] != right[word]) return false;
        }
        *index = member;
        *rule = original;
        return true;
    }
    return false;
}

} // namespace semantic_rule_action
