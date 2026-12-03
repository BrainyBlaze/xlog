use super::*;

// The first 25 words still identify the context's actual semantic bytes. The
// remaining header binds model rows, owned category ranges, shared program and
// rule descriptor roles (words[60..70] and words[73..77]), the shared rule
// coefficient tail band in table 1 (words[71..73]), and the cold frame.
pub(super) const HEADER_WORDS: usize = 78;
pub(super) const HEADER_VERSION: u64 = 3;
pub(super) const FRAME_VERSION: u64 = 7;
const FRAME_MAGIC: u64 = 0x584c4f474d4f444c;
pub(super) const FRAME_MEMBER_WORDS: usize = 33;
pub(super) const ROW_WIDTHS: [usize; 4] = [10, 6, 3, 18];
pub(super) const TEMPLATE_ROLES: usize = 9;
pub(super) const FRAME_HEADER_WORDS: usize = 4 + TEMPLATE_ROLES;

pub(super) fn valid_coefficient_count(has_program: bool, count: u64) -> bool {
    let unit = u64::from(xlog_ir::semantic_world::UNIT_RULE_COEFFICIENT_CODE);
    if !has_program {
        count == 0
    } else {
        count == 2 || count == unit
    }
}

pub(super) fn coefficient_code_at(ordinal: u64, count: u64) -> Option<u64> {
    let unit = u64::from(xlog_ir::semantic_world::UNIT_RULE_COEFFICIENT_CODE);
    if count == 2 {
        match ordinal {
            0 => Some(1),
            1 => Some(unit),
            _ => None,
        }
    } else if count == unit && ordinal < unit {
        Some(ordinal + 1)
    } else {
        None
    }
}

pub(super) fn coefficient_ordinal(code: u64, count: u64) -> Option<u64> {
    let unit = u64::from(xlog_ir::semantic_world::UNIT_RULE_COEFFICIENT_CODE);
    if count == 2 {
        match code {
            1 => Some(0),
            c if c == unit => Some(1),
            _ => None,
        }
    } else if count == unit && (1..=unit).contains(&code) {
        Some(code - 1)
    } else {
        None
    }
}

pub(super) fn coefficient_row(ordinal: u64, count: u64) -> Option<[u64; 6]> {
    let code = coefficient_code_at(ordinal, count)?;
    Some([0, 0, 0, 5, code, 0])
}

/// Extract the nine shared structural role extents from a codebook header:
/// 0: ProgramNode, 1: ProgramRoot, 2: ProgramGuard, 3: ProgramChild,
/// 4: ProgramLeaf, 5: RuleCell, 6: RulePredicate (head),
/// 7: RulePredicate (body), 8: RuleVariable.
pub(super) fn header_template_extents(
    word: impl Fn(usize) -> u64,
    base: usize,
) -> [u64; TEMPLATE_ROLES] {
    [
        word(base + 60),
        word(base + 61),
        word(base + 62),
        word(base + 63),
        word(base + 64),
        word(base + 73),
        word(base + 74),
        word(base + 74),
        word(base + 75),
    ]
}

/// Active local relative bound for each shared structural role.
pub(super) fn local_template_cap(words: &[u64], role: usize) -> u64 {
    match role {
        0..=4 => words[65 + role],
        5 => words[73],
        6 | 7 => words[74],
        8 => words[75],
        _ => unreachable!(),
    }
}

/// One immutable address-template bank, sized from every real composed context.
pub(super) fn template_count(table: usize, extents: &[u64; TEMPLATE_ROLES]) -> u64 {
    match table {
        0 => extents[0] + extents[1] + extents[5] + extents[6],
        1 => extents[2] + extents[3] + extents[7] + extents[8],
        2 => 0,
        3 => extents[4],
        _ => unreachable!(),
    }
}

pub(super) fn template_row(
    table: usize,
    mut ordinal: u64,
    extents: &[u64; TEMPLATE_ROLES],
) -> [u64; 18] {
    let mut row = [0; 18];
    match table {
        0 => {
            if ordinal < extents[0] {
                row[1] = u64::MAX - 1;
            } else {
                ordinal -= extents[0];
                if ordinal < extents[1] {
                    row[1] = u64::MAX - 2;
                } else {
                    ordinal -= extents[1];
                    if ordinal < extents[5] {
                        row[1] = u64::MAX - 3;
                    } else {
                        ordinal -= extents[5];
                        row[1] = u64::MAX;
                    }
                }
            }
            row[0] = ordinal;
        }
        1 => {
            if ordinal < extents[2] {
                row[3] = 3;
            } else {
                ordinal -= extents[2];
                if ordinal < extents[3] {
                    row[3] = 4;
                } else {
                    ordinal -= extents[3];
                    if ordinal < extents[7] {
                        row[3] = 1;
                    } else {
                        ordinal -= extents[7];
                        row[3] = 2;
                    }
                }
            }
            row[4] = ordinal;
        }
        3 => {
            row[0] = u64::MAX;
            row[1] = ordinal;
        }
        _ => unreachable!(),
    }
    row
}

pub(super) fn template_role(table: usize, row: &[u64]) -> Option<(usize, u64)> {
    match table {
        0 if row[2..10].iter().all(|&word| word == 0) => match row[1] {
            tag if tag == u64::MAX - 1 => Some((0, row[0])),
            tag if tag == u64::MAX - 2 => Some((1, row[0])),
            tag if tag == u64::MAX - 3 => Some((5, row[0])),
            u64::MAX => Some((6, row[0])),
            _ => None,
        },
        1 if row[0..3] == [0, 0, 0] && row[5] == 0 => match row[3] {
            3 => Some((2, row[4])),
            4 => Some((3, row[4])),
            1 => Some((7, row[4])),
            2 => Some((8, row[4])),
            _ => None,
        },
        3 if row[0] == u64::MAX && row[2..18].iter().all(|&word| word == 0) => Some((4, row[1])),
        _ => None,
    }
}

fn template_word_bound(extents: &[u64; TEMPLATE_ROLES]) -> Result<usize, SemanticTransitionError> {
    ROW_WIDTHS
        .into_iter()
        .enumerate()
        .try_fold(0usize, |bound, (table, width)| {
            usize::try_from(template_count(table, extents))
                .ok()
                .and_then(|count| count.checked_mul(width))
                .and_then(|count| bound.checked_add(count))
                .ok_or(SemanticTransitionError::GenerationExhausted)
        })
}

/// Process-local authority derived only from a completed native cold domain.
/// Fresh restoration reissues it from the complete ordered cold roster.
#[derive(Clone)]
pub struct SemanticFrozenModelContext {
    pub(super) catalogue: Arc<FrozenModelCatalogue>,
    pub(super) member: usize,
}

impl SemanticFrozenModelContext {
    pub fn for_member(&self, member: usize) -> Result<Self, SemanticTransitionError> {
        if member >= self.catalogue.members.len() {
            return Err(publication_input_error(
                "frozen model context member index is out of range",
            ));
        }
        Ok(Self {
            catalogue: Arc::clone(&self.catalogue),
            member,
        })
    }

    pub fn rule_library(&self) -> Option<Arc<SemanticEvaluationRuleLibrary>> {
        self.catalogue.member_rule_library(self.member)
    }
    pub fn require_budget(
        &self,
        budget: &SemanticReplayMaterialBudget,
    ) -> Result<(), SemanticTransitionError> {
        if !self.catalogue._reservation.budget.same_pool(budget) {
            return Err(publication_input_error(
                "frozen model context requires its original host capacity pool",
            ));
        }
        Ok(())
    }
}

impl SemanticReplayStateMaterialProof {
    pub fn require_frozen_model_context(
        &self,
        context: Option<&SemanticFrozenModelContext>,
    ) -> Result<(), SemanticTransitionError> {
        let header = &self.owner.codebook_header;
        match (header[40] != 0, context) {
            (false, None) => Ok(()),
            (true, Some(context)) if context.catalogue.matches_header(context.member, header) => {
                Ok(())
            }
            _ => Err(publication_input_error(
                "checkpoint model rows require the same freshly frozen original cold domain",
            )),
        }
    }
}

struct CatalogueMember {
    issuer: Arc<()>,
    content: SemanticTaskContentIdentity,
    words: Vec<u64>,
    program: Option<Identity256>,
    // The cold theory identity already commits the complete original ground
    // roster. Retain its observation order without allocating learned rows.
    original_observation_records: Vec<u32>,
    rule_library: Option<Arc<SemanticEvaluationRuleLibrary>>,
}

/// One original finite roster, claimed before any cold composition effect.
pub(super) struct ModelContextPreseal {
    issuers: Vec<Arc<()>>,
    pending: AtomicBool,
    _reservation: SemanticReplayMaterialReservation,
}

impl ModelContextPreseal {
    pub(super) fn member_ordinal(&self, issuer: &Arc<()>) -> Option<usize> {
        self.issuers
            .iter()
            .position(|original| Arc::ptr_eq(original, issuer))
    }
}

impl ModelContextPreseal {
    fn requires_roster(&self, contexts: &[&SemanticTransitionSession]) -> bool {
        self.issuers.len() == contexts.len()
            && self
                .issuers
                .iter()
                .zip(contexts)
                .all(|(issuer, context)| Arc::ptr_eq(issuer, &context.publication_issuer))
    }
}

/// All original cold recipes, in their immutable model-row order. It grants
/// no task authority: each projection retains only its own descriptor meanings.
pub(super) struct FrozenModelCatalogue {
    members: Vec<CatalogueMember>,
    frame: Vec<u64>,
    pub(super) template_extents: [u64; TEMPLATE_ROLES],
    pub(super) shared_coefficient_count: u64,
    binding: SemanticCatalogueBinding,
    statement_bytes: usize,
    _reservation: Arc<SemanticReplayMaterialReservation>,
}

fn normalized(words: &[u64]) -> impl Iterator<Item = u64> + '_ {
    words.iter().enumerate().map(|(index, &word)| {
        if matches!(index, 14..=16 | 21..=24) {
            0
        } else {
            word
        }
    })
}

impl FrozenModelCatalogue {
    pub(super) fn member_rule_library(
        &self,
        member: usize,
    ) -> Option<Arc<SemanticEvaluationRuleLibrary>> {
        self.members
            .get(member)
            .and_then(|member| member.rule_library.clone())
    }
    pub(super) fn member_count(&self) -> usize {
        self.members.len()
    }

    pub(super) fn member_words(&self, member: usize) -> Result<&[u64], SemanticTransitionError> {
        self.members
            .get(member)
            .map(|member| member.words.as_slice())
            .ok_or(SemanticTransitionError::ObservationMismatch)
    }

    pub(super) fn member_observation_records(
        &self,
        member: usize,
    ) -> Result<&[u32], SemanticTransitionError> {
        self.members
            .get(member)
            .map(|member| member.original_observation_records.as_slice())
            .ok_or(SemanticTransitionError::ObservationMismatch)
    }

    fn category_range(
        &self,
        table: usize,
        member: usize,
    ) -> Result<(u64, u64, u64), SemanticTransitionError> {
        if member >= self.members.len() {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        let count_word = 2 * table + 1;
        let mut total = 1u64;
        let mut begin = 1;
        let mut end = 1;
        for (ordinal, context) in self.members.iter().enumerate() {
            if ordinal == member {
                begin = total;
            }
            let templates = context.words[53 + 2 * table] - context.words[52 + 2 * table];
            let coeffs = if table == 1 { context.words[72] } else { 0 };
            total = context.words[count_word]
                .checked_sub(1 + templates + coeffs)
                .and_then(|count| total.checked_add(count))
                .ok_or(SemanticTransitionError::GenerationExhausted)?;
            if ordinal == member {
                end = total;
            }
        }
        let shared_coeffs = if table == 1 {
            self.shared_coefficient_count
        } else {
            0
        };
        total = total
            .checked_add(template_count(table, &self.template_extents))
            .and_then(|count| count.checked_add(shared_coeffs))
            .filter(|&count| count <= SEMANTIC_CATEGORY_CAPACITY as u64)
            .ok_or_else(|| {
                publication_input_error(
                    "immutable model field exceeds the categorical proof domain",
                )
            })?;
        Ok((total, begin, end))
    }

    fn matches_header(&self, member: usize, header: &[u64; HEADER_WORDS]) -> bool {
        let Some(selected) = self.members.get(member) else {
            return false;
        };
        header[40] != 0
            && words_identity(header, 25) == *self.binding.digest.as_bytes()
            && header[37] == self.statement_bytes as u64
            && header[38] == u64::from(self.members.iter().any(|member| member.program.is_some()))
            && header[39] == u64::from(selected.program.is_some())
            && header[41] == (self.frame.len() * size_of::<u64>()) as u64
            && header[42] == member as u64 + 1
            && header[43] == self.members.len() as u64
            && header[10..14] == selected.words[10..14]
            && header[52..71] == selected.words[52..71]
            && header[72..76] == selected.words[72..76]
            && header[76] == self.template_extents[6]
            && header[77] == 0
            && (0..ROW_WIDTHS.len()).all(|table| {
                self.category_range(table, member)
                    .is_ok_and(|(count, begin, end)| {
                        let shared_coeffs = if table == 1 {
                            self.shared_coefficient_count
                        } else {
                            0
                        };
                        let template_end = count - shared_coeffs;
                        header[2 * table + 1] == count
                            && header[29 + 2 * table] == begin
                            && header[30 + 2 * table] == end
                            && header[44 + 2 * table]
                                == template_end - template_count(table, &self.template_extents)
                            && header[45 + 2 * table] == template_end
                            && (table != 1 || header[71] == template_end)
                    })
            })
    }

    #[cfg(feature = "semantic-policy")]
    pub(super) fn context_for_header(
        self: &Arc<Self>,
        header: &[u64; HEADER_WORDS],
    ) -> Result<SemanticFrozenModelContext, SemanticTransitionError> {
        let member = header[42]
            .checked_sub(1)
            .and_then(|member| usize::try_from(member).ok())
            .filter(|&member| self.matches_header(member, header));
        if let Some(member) = member {
            return Ok(SemanticFrozenModelContext {
                catalogue: Arc::clone(self),
                member,
            });
        }
        Err(publication_input_error(
            "original source geometry changed its context-owned model row resolution",
        ))
    }

    fn new(
        sessions: &[&mut SemanticTransitionSession],
        statement_bytes: usize,
        reservation: SemanticReplayMaterialReservation,
    ) -> Result<Arc<Self>, SemanticTransitionError> {
        let mut members = Vec::new();
        members
            .try_reserve_exact(sessions.len())
            .map_err(|error| runtime_error("model context roster allocation", error))?;
        let mut frame_words = FRAME_HEADER_WORDS;
        let mut template_extents = [0; TEMPLATE_ROLES];
        let mut shared_coefficient_count = 0u64;
        for session in sessions {
            let mut words = Vec::new();
            words
                .try_reserve_exact(session.codebooks.words.len())
                .map_err(|error| runtime_error("model context recipe allocation", error))?;
            words.extend(normalized(&session.codebooks.words));
            let local_extents = header_template_extents(|index| words[index], 0);
            for (extent, local) in template_extents.iter_mut().zip(local_extents) {
                *extent = (*extent).max(local);
            }
            shared_coefficient_count = shared_coefficient_count.max(words[72]);
            frame_words = frame_words
                .checked_add(FRAME_MEMBER_WORDS)
                .and_then(|size| size.checked_add(HEADER_WORDS))
                .and_then(|size| {
                    size.checked_add(session.rule_library.as_ref().map_or(0, |library| {
                        library.declaration().len().div_ceil(8) + 25 * library.rules().len()
                    }))
                })
                .ok_or(SemanticTransitionError::GenerationExhausted)?;
            let mut original_observation_records = Vec::new();
            original_observation_records
                .try_reserve_exact(session.cold_observation_records.len())
                .map_err(|error| runtime_error("frozen observation roster allocation", error))?;
            if original_observation_records.capacity() != session.cold_observation_records.len() {
                return Err(publication_input_error(
                    "frozen observation roster exceeds its original host reservation",
                ));
            }
            original_observation_records.extend_from_slice(&session.cold_observation_records);
            members.push(CatalogueMember {
                issuer: Arc::clone(&session.publication_issuer),
                content: session
                    .cold_content
                    .as_ref()
                    .expect("checked cold content")
                    .0,
                words,
                program: session.codebooks.program_binding,
                original_observation_records,
                rule_library: session.rule_library.clone(),
            });
        }
        let mut frame = Vec::new();
        frame
            .try_reserve_exact(frame_words)
            .map_err(|error| runtime_error("model context frame allocation", error))?;
        frame.extend([
            FRAME_MAGIC,
            FRAME_VERSION,
            statement_bytes as u64,
            members.len() as u64,
        ]);
        frame.extend(template_extents);
        for member in &members {
            for identity in [
                member.content.query,
                member.content.theory_program,
                member.content.result,
            ] {
                frame.extend(identity_words(*identity.as_bytes()));
            }
            frame.push(u64::from(member.program.is_some()));
            frame.extend(identity_words(
                member
                    .program
                    .map_or([0; 32], |identity| *identity.as_bytes()),
            ));
            frame.push(member.words.len() as u64);
            frame.push(u64::from(member.rule_library.is_some()));
            frame.extend(identity_words(
                member
                    .rule_library
                    .as_ref()
                    .map_or([0; 32], |library| *library.digest().as_bytes()),
            ));
            frame.extend(identity_words(
                member
                    .rule_library
                    .as_ref()
                    .map_or([0; 32], |library| *library.binding().as_bytes()),
            ));
            frame.push(
                member
                    .rule_library
                    .as_ref()
                    .map_or(0, |library| library.declaration().len()) as u64,
            );
            frame.push(
                member
                    .rule_library
                    .as_ref()
                    .map_or(0, |library| library.rules().len()) as u64,
            );
            // The complete recipe already has one immutable owner. Its rows
            // and payload are resolved from the projection; address templates
            // are reconstructed from the original local extents.
            let mut recipe_hash = Sha256::new();
            for &word in &member.words {
                recipe_hash.update(word.to_le_bytes());
            }
            frame.extend(identity_words(recipe_hash.finalize().into()));
            frame.extend_from_slice(&member.words[..HEADER_WORDS]);
            if let Some(library) = &member.rule_library {
                for chunk in library.declaration().chunks(8) {
                    let mut bytes = [0; 8];
                    bytes[..chunk.len()].copy_from_slice(chunk);
                    frame.push(u64::from_le_bytes(bytes));
                }
                for &rule in library.rules() {
                    frame.extend(semantic_program_rule_words(rule));
                }
            }
        }
        let mut hash = Sha256::new();
        hash.update(b"xlog.semantic.immutable-model-catalogue.v7\0");
        hash.update(CATALOGUE_DIGEST);
        for &word in &frame {
            hash.update(word.to_le_bytes());
        }
        let binding = SemanticCatalogueBinding {
            generation: CATALOGUE_GENERATION,
            digest: Identity256::from_bytes(hash.finalize().into()),
        };
        Ok(Arc::new(Self {
            members,
            frame,
            template_extents,
            shared_coefficient_count,
            binding,
            statement_bytes,
            _reservation: Arc::new(reservation),
        }))
    }

    fn projection_word_bound(&self) -> Result<usize, SemanticTransitionError> {
        let overflow = || SemanticTransitionError::GenerationExhausted;
        let mut words = HEADER_WORDS
            .checked_add(self.frame.len())
            .ok_or_else(overflow)?;
        for (table, width) in ROW_WIDTHS.into_iter().enumerate() {
            let (count, _, _) = self.category_range(table, 0)?;
            words = usize::try_from(count)
                .ok()
                .and_then(|count| count.checked_mul(width))
                .and_then(|count| words.checked_add(count))
                .ok_or_else(overflow)?;
        }
        for member in &self.members {
            words = member
                .words
                .len()
                .checked_sub(member.words[8] as usize / 8)
                .and_then(|count| words.checked_add(count))
                .ok_or_else(overflow)?;
        }
        Ok(words)
    }

    fn project(
        &self,
        original_words: &[u64],
        original_program: Option<Identity256>,
        original_binding: SemanticCatalogueBinding,
        member: usize,
    ) -> Result<Vec<u64>, SemanticTransitionError> {
        let selected = self
            .members
            .get(member)
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        if selected.program != original_program
            || !normalized(original_words).eq(selected.words.iter().copied())
        {
            return Err(publication_input_error(
                "model catalogue requires its original cold context recipe",
            ));
        }
        let word_bound = self.projection_word_bound()?;
        let mut words = Vec::new();
        words
            .try_reserve_exact(word_bound)
            .map_err(|error| runtime_error("model context projection allocation", error))?;
        words.resize(HEADER_WORDS, 0);
        words[..25].copy_from_slice(&original_words[..25]);
        words[52..71].copy_from_slice(&original_words[52..71]);
        words[72..76].copy_from_slice(&original_words[72..76]);
        words[76] = self.template_extents[6];
        words[77] = 0;
        words[21..25].fill(0);
        words[25..29].copy_from_slice(&identity_words(*self.binding.digest.as_bytes()));
        words[37] = self.statement_bytes as u64;
        words[38] = u64::from(self.members.iter().any(|member| member.program.is_some()));
        words[39] = u64::from(selected.program.is_some());
        words[42] = member as u64 + 1;
        words[43] = self.members.len() as u64;
        for (table, width) in ROW_WIDTHS.into_iter().enumerate() {
            let count_word = 2 * table + 1;
            let (count, begin, end) = self.category_range(table, member)?;
            let shared_coeffs = if table == 1 {
                self.shared_coefficient_count
            } else {
                0
            };
            let template_end = count - shared_coeffs;
            words[2 * table] = words.len() as u64;
            words[count_word] = count;
            words[29 + 2 * table] = begin;
            words[30 + 2 * table] = end;
            words[44 + 2 * table] = template_end - template_count(table, &self.template_extents);
            words[45 + 2 * table] = template_end;
            if table == 1 {
                words[71] = template_end;
            }
            // One intrinsic NULL, followed by every ordered occurrence roster.
            words.extend(std::iter::repeat_n(0, width));
            let mut payload_offset = 0u64;
            for context in &self.members {
                let start = context.words[2 * table] as usize;
                let ordinary_end = if table == 1 {
                    context.words[71] as usize
                } else {
                    context.words[count_word] as usize
                };
                for category in 1..ordinary_end {
                    if (context.words[52 + 2 * table]..context.words[53 + 2 * table])
                        .contains(&(category as u64))
                    {
                        continue;
                    }
                    let row = words.len();
                    words.extend_from_slice(
                        &context.words[start + width * category..start + width * (category + 1)],
                    );
                    if table == 2 || table == 1 && words[row + 2] != 0 {
                        words[row] = words[row]
                            .checked_add(payload_offset)
                            .ok_or(SemanticTransitionError::GenerationExhausted)?;
                    }
                }
                payload_offset = (context.words.len() as u64)
                    .checked_mul(size_of::<u64>() as u64)
                    .and_then(|length| length.checked_sub(context.words[8]))
                    .and_then(|length| payload_offset.checked_add(length))
                    .ok_or(SemanticTransitionError::GenerationExhausted)?;
            }
            for ordinal in 0..template_count(table, &self.template_extents) {
                words.extend_from_slice(
                    &template_row(table, ordinal, &self.template_extents)[..width],
                );
            }
            if table == 1 {
                for ordinal in 0..self.shared_coefficient_count {
                    let row = coefficient_row(ordinal, self.shared_coefficient_count)
                        .ok_or(SemanticTransitionError::ObservationMismatch)?;
                    words.extend_from_slice(&row);
                }
            }
        }
        words[8] = (words.len() * 8) as u64;
        for context in &self.members {
            words.extend_from_slice(&context.words[context.words[8] as usize / 8..]);
        }
        words[40] = (words.len() * 8) as u64;
        words[41] = (self.frame.len() * 8) as u64;
        words.extend_from_slice(&self.frame);
        words[9] = (words.len() * 8) as u64 - words[8];
        let mut hash = Sha256::new();
        hash.update(b"xlog.semantic.model-context-resolution.v1\0");
        hash.update(original_binding.digest.as_bytes());
        for &word in &words {
            hash.update(word.to_le_bytes());
        }
        words[21..25].copy_from_slice(&identity_words(hash.finalize().into()));
        validate_frozen_codebook_frame(words.len(), |index| words[index])?;
        Ok(words)
    }
}

impl ActionCodebooks {
    /// Derive the canonical descriptors only after their original admitted
    /// records and program have acquired the full host allocation envelope.
    pub(super) fn derive_with_material_budget(
        admission: &SemanticAdmission,
        owner: u64,
        program: Option<&crate::SemanticProgramAdmission>,
        semantic_context: Option<&SemanticWorldContext>,
        budget: &SemanticReplayMaterialBudget,
    ) -> Result<Self, SemanticTransitionError> {
        let bound = Self::derivation_allocation_bound(admission, program, semantic_context)?;
        let mut reservation = budget.reserve_auxiliary(bound as u64)?;
        let mut codebooks = Self::derive(admission, owner, program, semantic_context)?;
        let retained = codebooks
            .descriptor_allocation_bytes()?
            .checked_add(
                codebooks
                    .words
                    .capacity()
                    .checked_mul(size_of::<u64>())
                    .ok_or(SemanticTransitionError::GenerationExhausted)?,
            )
            .and_then(|bytes| {
                codebooks
                    .components
                    .capacity()
                    .checked_mul(size_of::<SemanticComponent>())
                    .and_then(|components| bytes.checked_add(components))
            })
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        retain_codebook_allocation(&mut reservation, retained)?;
        codebooks.derivation_reservation = Some(Arc::new(reservation));
        Ok(codebooks)
    }

    fn descriptor_allocation_bytes(&self) -> Result<usize, SemanticTransitionError> {
        let mut bytes = size_of::<SemanticReplayMaterialReservation>() + 2 * size_of::<usize>();
        for descriptors in [
            &self.targets,
            &self.operands,
            &self.qualifiers,
            &self.leaves,
        ] {
            bytes = descriptors
                .capacity()
                .checked_mul(size_of::<SemanticActionDescriptor>())
                .and_then(|capacity| bytes.checked_add(capacity))
                .ok_or(SemanticTransitionError::GenerationExhausted)?;
            for descriptor in descriptors {
                let payload = match descriptor {
                    SemanticActionDescriptor::Operand {
                        sort_label,
                        encoded_value,
                        ..
                    } => sort_label.capacity().checked_add(encoded_value.capacity()),
                    SemanticActionDescriptor::QualifierBundle { records } => {
                        records.capacity().checked_mul(size_of::<u32>())
                    }
                    SemanticActionDescriptor::Target { .. }
                    | SemanticActionDescriptor::SupportEvent { .. }
                    | SemanticActionDescriptor::RulePredicate { .. }
                    | SemanticActionDescriptor::RuleVariable { .. }
                    | SemanticActionDescriptor::ProgramNode { .. }
                    | SemanticActionDescriptor::ProgramRoot { .. }
                    | SemanticActionDescriptor::ProgramGuard { .. }
                    | SemanticActionDescriptor::ProgramChild { .. }
                    | SemanticActionDescriptor::ProgramLeaf { .. }
                    | SemanticActionDescriptor::RuleCell { .. }
                    | SemanticActionDescriptor::RuleCoefficient { .. } => Some(0),
                }
                .ok_or(SemanticTransitionError::GenerationExhausted)?;
                bytes = bytes
                    .checked_add(payload)
                    .ok_or(SemanticTransitionError::GenerationExhausted)?;
            }
        }
        Ok(bytes)
    }

    fn derivation_allocation_bound(
        admission: &SemanticAdmission,
        program: Option<&crate::SemanticProgramAdmission>,
        semantic_context: Option<&SemanticWorldContext>,
    ) -> Result<usize, SemanticTransitionError> {
        let overflow = || SemanticTransitionError::GenerationExhausted;
        let add = |left: usize, right: usize| left.checked_add(right).ok_or_else(overflow);
        let mul = |left: usize, right: usize| left.checked_mul(right).ok_or_else(overflow);
        // Vec growth can double its reached extent and has a small minimum.
        let vector = |count: usize, width: usize| mul(add(mul(count, 2)?, 8)?, width);
        let records = admission.records();
        if records.records.len() != admission.encoded_records.len() {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        let mut argument_count = 0usize;
        let mut operand_bytes = 0usize;
        let mut operand_sorts = 0usize;
        let mut qualifier_rows = 1usize;
        let mut qualifier_references = 0usize;
        let mut qualifier_keys = 4usize;
        for (record, encoded) in records.records.iter().zip(&admission.encoded_records) {
            let predicate = records
                .predicates
                .iter()
                .find(|predicate| predicate.predicate == record.predicate)
                .ok_or(SemanticTransitionError::ObservationMismatch)?;
            argument_count = add(argument_count, encoded.arguments.len())?;
            for (index, range) in encoded.arguments.iter().enumerate() {
                let value = encoded
                    .bytes
                    .get(range.clone())
                    .ok_or(SemanticTransitionError::ObservationMismatch)?;
                operand_bytes = add(operand_bytes, value.len())?;
                operand_sorts = add(
                    operand_sorts,
                    predicate
                        .schema
                        .sort_labels()
                        .get(index)
                        .ok_or(SemanticTransitionError::ObservationMismatch)?
                        .len(),
                )?;
            }
            if predicate.role == SemanticRecordRole::Statement {
                qualifier_rows = add(qualifier_rows, 1)?;
                qualifier_references = add(qualifier_references, record.qualifiers.len())?;
                qualifier_keys = add(qualifier_keys, 4)?;
                for &index in &record.qualifiers {
                    let atom = admission
                        .encoded_records
                        .get(index as usize)
                        .ok_or(SemanticTransitionError::ObservationMismatch)?;
                    qualifier_keys = add(qualifier_keys, add(8, atom.bytes.len())?)?;
                }
            }
        }
        let mut sort_count = 0usize;
        let mut sort_bytes = 0usize;
        for predicate in &records.predicates {
            sort_count = add(sort_count, predicate.schema.sort_labels().len())?;
            for sort in predicate.schema.sort_labels() {
                sort_bytes = add(sort_bytes, sort.len())?;
            }
        }
        let mut leaf_keys = 0usize;
        for support in &records.supports {
            leaf_keys = add(leaf_keys, 8 + 4 + 4 * 8)?;
            for index in [
                support.provenance,
                support.source,
                support.context,
                support.scope,
            ] {
                let atom = admission
                    .encoded_records
                    .get(index as usize)
                    .ok_or(SemanticTransitionError::ObservationMismatch)?;
                leaf_keys = add(leaf_keys, atom.bytes.len())?;
            }
        }
        let additional = program.map_or(0, |program| program.predicate_count as usize);
        let image_targets = program.map_or(0, |p| p.image.nodes.len() + p.image.roots.len());
        let image_operands = program.map_or(0, |p| p.image.guards.len() + p.image.nodes.len());
        let rule_cells = program
            .map(|program| {
                add(
                    program.initial_rules.len(),
                    program.image.mutation_capacity as usize,
                )
            })
            .transpose()?
            .unwrap_or(0);
        let targets = add(
            add(add(records.predicates.len(), additional)?, image_targets)?,
            rule_cells,
        )?;
        let operands = add(
            add(add(argument_count, additional)?, image_operands)?,
            program.map_or(0, |_| {
                4 + Self::rule_coefficient_codes(semantic_context).len()
            }),
        )?;
        let leaves = add(
            records.supports.len(),
            program.map_or(0, |p| p.image.leaves.len()),
        )?;
        let payload = add(
            operand_bytes,
            add(mul(qualifier_rows, 4)?, mul(qualifier_references, 32)?)?,
        )?;
        let mut words = HEADER_WORDS;
        for (count, width) in [
            (targets, 10),
            (operands, 6),
            (qualifier_rows, 3),
            (leaves, 18),
        ] {
            words = add(words, mul(add(count, 1)?, width)?)?;
        }
        words = add(words, add(payload, 7)? / 8)?;
        let mut bound = size_of::<SemanticReplayMaterialReservation>() + 2 * size_of::<usize>();
        for count in [targets, operands, qualifier_rows, leaves] {
            bound = add(bound, vector(count, size_of::<SemanticActionDescriptor>())?)?;
        }
        bound = add(
            bound,
            add(
                add(operand_bytes, operand_sorts)?,
                mul(qualifier_references, size_of::<u32>())?,
            )?,
        )?;
        bound = add(bound, vector(words, size_of::<u64>())?)?;
        bound = add(bound, mul(COMPONENT_COUNT, size_of::<SemanticComponent>())?)?;
        // Bound every original ordered index before deduplication, together
        // with its typed keys, temporary row vectors and encoded payloads.
        let mut index =
            |entries: usize, key: usize, value: usize| -> Result<(), SemanticTransitionError> {
                bound = add(
                    bound,
                    mul(
                        entries,
                        OwnedPublicationMaterial::tree_node_bound(key, value)?,
                    )?,
                )?;
                Ok(())
            };
        index(
            records.predicates.len(),
            size_of::<u64>(),
            size_of::<&crate::SemanticPredicateRecord>(),
        )?;
        index(sort_count, size_of::<String>(), 0)?;
        index(sort_count, size_of::<String>(), size_of::<u64>())?;
        index(
            records.predicates.len(),
            size_of::<[u8; 8]>(),
            size_of::<(Vec<u64>, SemanticActionDescriptor)>(),
        )?;
        index(
            argument_count,
            size_of::<Vec<u8>>(),
            size_of::<(Vec<u8>, u64, u64, u64, u64, SemanticActionDescriptor)>(),
        )?;
        index(
            qualifier_rows,
            size_of::<Vec<u8>>(),
            size_of::<(Vec<u32>, u32)>(),
        )?;
        index(
            leaves,
            size_of::<(Vec<u8>, usize)>(),
            size_of::<(Vec<u64>, SemanticActionDescriptor)>(),
        )?;
        bound = add(bound, sort_bytes)?;
        bound = add(
            bound,
            mul(records.predicates.len(), vector(10, size_of::<u64>())?)?,
        )?;
        bound = add(bound, mul(leaves, vector(18, size_of::<u64>())?)?)?;
        bound = add(
            bound,
            add(
                mul(operand_bytes, 4)?,
                add(mul(operand_sorts, 2)?, mul(argument_count, 8)?)?,
            )?,
        )?;
        bound = add(bound, vector(qualifier_keys, 1)?)?;
        bound = add(bound, mul(qualifier_rows, 8)?)?;
        bound = add(bound, add(mul(leaf_keys, 4)?, mul(leaves, 16)?)?)?;
        add(bound, vector(add(payload, 7)?, 1)?)
    }

    pub(super) fn bind_admission_words(
        admission: &SemanticAdmission,
        owner: u64,
        program: Option<Identity256>,
        words: &mut [u64],
    ) -> Result<SemanticCatalogueBinding, SemanticTransitionError> {
        if words.len() < HEADER_WORDS
            || words[10..14] != identity_words(*admission.schema_generation().as_bytes())
        {
            return Err(publication_input_error(
                "action catalogue changes its original schema",
            ));
        }
        words[14] = owner;
        words[15] = admission.base().slot() as u64;
        words[16] = admission.base().generation();
        words[17..21].copy_from_slice(&identity_words(
            *admission.base_snapshot().digest().as_bytes(),
        ));
        words[21..25].fill(0);
        let mut hash = Sha256::new();
        hash.update(b"xlog.semantic.action-binding.v5\0");
        hash.update(CATALOGUE_DIGEST);
        hash.update(admission.identity().as_bytes());
        if let Some(identity) = program {
            hash.update(identity.as_bytes());
        }
        for &word in words.iter() {
            hash.update(word.to_le_bytes());
        }
        let digest = Identity256::from_bytes(hash.finalize().into());
        words[21..25].copy_from_slice(&identity_words(*digest.as_bytes()));
        Ok(SemanticCatalogueBinding {
            generation: CATALOGUE_GENERATION,
            digest,
        })
    }

    /// Rebind runtime root coordinates without rebuilding immutable meanings.
    /// The original projection reservation already encloses the retained old
    /// words, one local recipe, its replacement projection and both component
    /// rosters. The restore caller owns the unprojected and pinned-copy claim.
    pub(super) fn rebind_restored_root(
        &mut self,
        admission: &SemanticAdmission,
        owner: u64,
        program: Option<&crate::SemanticProgramAdmission>,
    ) -> Result<(), SemanticTransitionError> {
        let program_binding = program.map(Self::program_binding);
        if program_binding != self.program_binding {
            return Err(publication_input_error(
                "restored catalogue changes its original program",
            ));
        }
        let original = match &self.model_catalogue {
            Some((catalogue, member)) => {
                &catalogue
                    .members
                    .get(*member)
                    .ok_or(SemanticTransitionError::ObservationMismatch)?
                    .words
            }
            None => &self.words,
        };
        let mut words = Vec::new();
        words
            .try_reserve_exact(original.len())
            .map_err(|error| runtime_error("restored catalogue allocation", error))?;
        words.extend_from_slice(original);
        let local_binding =
            Self::bind_admission_words(admission, owner, program_binding, &mut words)?;
        if let Some((catalogue, member)) = &self.model_catalogue {
            words = catalogue.project(&words, program_binding, local_binding, *member)?;
        }
        let (components, input_cells) = Self::component_geometry(&words, program.is_some())?;
        if words.len() != self.words.len() || input_cells != self.input_cells {
            return Err(publication_input_error(
                "restored catalogue changes its allocated geometry",
            ));
        }
        self.binding.digest = Identity256::from_bytes(words_identity(&words, 21));
        self.words = words;
        self.components = components.into_iter().collect();
        Ok(())
    }

    pub(super) fn project_model_catalogue(
        &mut self,
        catalogue: Arc<FrozenModelCatalogue>,
        member: usize,
    ) -> Result<(), SemanticTransitionError> {
        let word_bound = catalogue.projection_word_bound()?;
        let bytes = word_bound
            .checked_mul(3 * size_of::<u64>())
            .and_then(|bytes| {
                bytes.checked_add(2 * COMPONENT_COUNT * size_of::<SemanticComponent>())
            })
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        let reservation = catalogue
            ._reservation
            .budget
            .reserve_auxiliary(bytes as u64)?;
        let words = catalogue.project(&self.words, self.program_binding, self.binding, member)?;
        let (components, cells) = Self::component_geometry(&words, self.program_binding.is_some())?;
        self.binding.digest = Identity256::from_bytes(words_identity(&words, 21));
        self.words = words;
        self.components = components.into_iter().collect();
        self.input_cells = cells;
        self.model_catalogue = Some((catalogue, member));
        self.model_projection_reservation = Some(Arc::new(reservation));
        Ok(())
    }
}

fn retain_codebook_allocation(
    reservation: &mut SemanticReplayMaterialReservation,
    bytes: usize,
) -> Result<(), SemanticTransitionError> {
    let bytes = u64::try_from(bytes).map_err(|_| SemanticTransitionError::GenerationExhausted)?;
    let released = reservation
        .charged_bytes
        .checked_sub(bytes)
        .ok_or_else(|| {
            publication_input_error(
                "derived action codebooks exceed their original host allocation envelope",
            )
        })?;
    let mut used = reservation
        .budget
        .owner
        .used
        .lock()
        .map_err(|_| SemanticTransitionError::Poisoned)?;
    *used = used
        .checked_sub(released)
        .ok_or(SemanticTransitionError::ObservationMismatch)?;
    reservation.payload_bytes = bytes;
    reservation.charged_bytes = bytes;
    Ok(())
}

fn words_identity(words: &[u64], begin: usize) -> [u8; 32] {
    let mut identity = [0; 32];
    for (bytes, word) in identity.chunks_exact_mut(8).zip(&words[begin..begin + 4]) {
        bytes.copy_from_slice(&word.to_le_bytes());
    }
    identity
}

struct ContextBuffers {
    words: Vec<u64>,
    components: Vec<SemanticComponent>,
    cells: usize,
    logits: TrackedCudaSlice<f32>,
    support: TrackedCudaSlice<u8>,
    codebooks: TrackedCudaSlice<u64>,
    device_components: TrackedCudaSlice<SemanticComponent>,
}

impl ContextBuffers {
    fn allocate(
        session: &SemanticTransitionSession,
        catalogue: &FrozenModelCatalogue,
        member: usize,
    ) -> Result<Self, SemanticTransitionError> {
        let words = catalogue.project(
            &session.codebooks.words,
            session.codebooks.program_binding,
            session.codebooks.binding,
            member,
        )?;
        Self::allocate_words(session, words, session.codebooks.program_binding.is_some())
    }

    fn allocate_words(
        session: &SemanticTransitionSession,
        words: Vec<u64>,
        has_program: bool,
    ) -> Result<Self, SemanticTransitionError> {
        let (components, cells) = ActionCodebooks::component_geometry(&words, has_program)?;
        let components: Vec<_> = components.into_iter().collect();
        let bytes = cells
            .checked_mul(size_of::<f32>() + size_of::<u8>())
            .and_then(|bytes| {
                words
                    .len()
                    .checked_mul(8)
                    .and_then(|words| bytes.checked_add(words))
            })
            .and_then(|bytes| bytes.checked_add(COMPONENT_COUNT * size_of::<SemanticComponent>()))
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        let mut reservation = session
            .provider
            .memory()
            .reserve_bytes(bytes as u64)
            .map_err(|error| runtime_error("model context allocation", error))?;
        Ok(Self {
            logits: reservation
                .alloc::<f32>(cells)
                .map_err(|error| runtime_error("model context logits", error))?,
            support: reservation
                .alloc::<u8>(cells)
                .map_err(|error| runtime_error("model context support", error))?,
            codebooks: reservation
                .alloc::<u64>(words.len())
                .map_err(|error| runtime_error("model context codebooks", error))?,
            device_components: reservation
                .alloc::<SemanticComponent>(COMPONENT_COUNT)
                .map_err(|error| runtime_error("model context components", error))?,
            words,
            components,
            cells,
        })
    }

    fn install(
        self,
        session: &mut SemanticTransitionSession,
        catalogue: Arc<FrozenModelCatalogue>,
        member: usize,
    ) {
        session.codebooks.model_catalogue = Some((catalogue, member));
        self.install_storage(session);
        session.codebooks.model_projection_reservation = None;
    }

    fn install_storage(self, session: &mut SemanticTransitionSession) {
        session.codebooks.binding.digest = Identity256::from_bytes(words_identity(&self.words, 21));
        session.codebooks.words = self.words;
        session.codebooks.components = self.components;
        session.codebooks.input_cells = self.cells;
        session.logits = self.logits;
        session.support = self.support;
        session.device_codebooks = self.codebooks;
        session.device_components = self.device_components;
    }
}

/// Replace the descriptor buffers of the same unimported cold Session. The
/// caller retains the original admission/program composition across Unknown.
pub(super) fn install_cold_action_codebooks(
    session: &mut SemanticTransitionSession,
    mut codebooks: ActionCodebooks,
) -> Result<(), SemanticTransitionError> {
    let bytes = codebooks
        .words
        .capacity()
        .checked_add(codebooks.words.len())
        .and_then(|words| words.checked_mul(size_of::<u64>()))
        .and_then(|bytes| {
            codebooks
                .components
                .capacity()
                .checked_mul(size_of::<SemanticComponent>())
                .and_then(|components| bytes.checked_add(components))
        })
        .and_then(|bytes| {
            bytes.checked_add(
                2 * COMPONENT_COUNT * size_of::<SemanticComponent>()
                    + size_of::<ContextBuffers>()
                    + size_of::<OriginalSessionCodebooks>()
                    + state_restoration::OriginalDeviceWrite::metadata_allocation_bytes::<u64>()
                    + state_restoration::OriginalDeviceWrite::metadata_allocation_bytes::<
                        SemanticComponent,
                    >()
                    + 8 * size_of::<usize>(),
            )
        })
        .ok_or(SemanticTransitionError::GenerationExhausted)?;
    let reservation = Arc::new(
        session
            .replay_material_budget
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?
            .reserve_auxiliary(bytes as u64)?,
    );
    // The upload owner now covers the moved words and overlapping component
    // arrays. Descriptor payloads retain their independent derivation claim.
    let descriptor_bytes = codebooks.descriptor_allocation_bytes()?;
    let derivation = codebooks.derivation_reservation.as_mut().ok_or_else(|| {
        publication_input_error(
            "cold context descriptors require their original preallocated host owner",
        )
    })?;
    if !derivation.budget.same_pool(&reservation.budget) {
        return Err(publication_input_error(
            "cold context descriptor storage changed its original host pool",
        ));
    }
    retain_codebook_allocation(
        Arc::get_mut(derivation).ok_or_else(|| {
            publication_input_error("cold context descriptor allocation is already shared")
        })?,
        descriptor_bytes,
    )?;
    let buffers = ContextBuffers::allocate_words(
        session,
        std::mem::take(&mut codebooks.words),
        codebooks.program_binding.is_some(),
    )?;
    let mut writes = Vec::new();
    writes
        .try_reserve_exact(2)
        .map_err(|error| runtime_error("cold context upload roster allocation", error))?;
    writes.push(state_restoration::OriginalDeviceWrite::new_with_owner(
        &session.stream,
        &buffers.words,
        buffers.codebooks.view(),
        true,
        Some(Arc::clone(&reservation)),
    )?);
    writes.push(state_restoration::OriginalDeviceWrite::new_with_owner(
        &session.stream,
        &buffers.components,
        buffers.device_components.view(),
        true,
        Some(Arc::clone(&reservation)),
    )?);
    let original = Arc::new(Mutex::new(OriginalSessionCodebooks {
        writes,
        cursor: 0,
        poisoned: false,
        complete: false,
        retired: false,
        _model_catalogue: None,
    }));
    codebooks.model_projection_reservation = Some(reservation);
    session.codebooks = codebooks;
    buffers.install_storage(session);
    session.construction_codebooks = Some(original);
    session.construction_pending = Arc::new(AtomicBool::new(true));
    session.resolve_constructor_codebooks(true)
}

impl SemanticTransitionSession {
    pub(super) fn has_pending_model_context_preseal(&self) -> bool {
        self.model_context_preseal
            .as_ref()
            .is_some_and(|preseal| preseal.pending.load(Ordering::Acquire))
    }

    pub(super) fn require_original_model_context_preseal(
        &self,
        donor: &Self,
    ) -> Result<Arc<ModelContextPreseal>, SemanticTransitionError> {
        let preseal = self
            .model_context_preseal
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        if !preseal.pending.load(Ordering::Acquire)
            || donor
                .model_context_preseal
                .as_ref()
                .is_none_or(|original| !Arc::ptr_eq(preseal, original))
            || preseal
                .issuers
                .get(1)
                .is_none_or(|issuer| !Arc::ptr_eq(issuer, &donor.publication_issuer))
            || !preseal
                .issuers
                .iter()
                .skip(2)
                .any(|issuer| Arc::ptr_eq(issuer, &self.publication_issuer))
        {
            return Err(publication_input_error(
                "evaluation context requires its original ordered cold roster",
            ));
        }
        Ok(Arc::clone(preseal))
    }

    fn require_cold_model_contexts(
        contexts: &[&mut Self],
    ) -> Result<SemanticReplayMaterialBudget, SemanticTransitionError> {
        for context in contexts {
            if let Some(preseal) = &context.model_context_preseal {
                context.ensure_rebindable_except_model_context_preseal(preseal)?;
            } else {
                context.ensure_rebindable()?;
            }
            #[cfg(feature = "semantic-policy")]
            if context.policy.is_some()
                || context.pending_policy.is_some()
                || context.prepared_policy.is_some()
            {
                return Err(publication_input_error(
                    "model context domain cannot change an allocated policy owner",
                ));
            }
            if context.cold_content.is_none()
                || context.cold_statement_records.is_empty()
                || context.task.is_some()
                || context.publication.is_some()
                || context.captured.is_some()
                || context.codebooks.model_catalogue.is_some()
                || !context.model_owners.is_empty()
                || context.text_binding.is_some()
                || context.next_proposal != 0
            {
                return Err(publication_input_error("model context domain must freeze once from the complete original cold roster before model use"));
            }
        }
        let first = &*contexts[0];
        let budget = first
            .replay_material_budget
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        for context in contexts.iter().skip(1) {
            if !Arc::ptr_eq(first.provider.memory(), context.provider.memory())
                || first.domain.stream_id() != context.domain.stream_id()
            {
                return Err(publication_input_error(
                    "model contexts require the original allocator and serial stream",
                ));
            }
            if context
                .replay_material_budget
                .as_ref()
                .is_none_or(|other| !budget.same_pool(other))
            {
                return Err(publication_input_error(
                    "model contexts require one original host material capacity pool",
                ));
            }
        }
        Ok(budget.clone())
    }

    pub fn begin_model_contexts(
        contexts: &mut [&mut Self],
    ) -> Result<bool, SemanticTransitionError> {
        if contexts.len() < 2 {
            return Err(publication_input_error(
                "model contexts require an ordered source, target and optional evaluation roster",
            ));
        }
        for (member, context) in contexts.iter().enumerate() {
            if contexts[..member]
                .iter()
                .any(|prior| Arc::ptr_eq(&prior.publication_issuer, &context.publication_issuer))
            {
                return Err(publication_input_error(
                    "model contexts require distinct original cold owners",
                ));
            }
        }
        if contexts
            .iter()
            .any(|context| context.model_context_preseal.is_some())
        {
            let preseal = contexts[0].model_context_preseal.as_ref().ok_or_else(|| {
                publication_input_error("model contexts cannot replace an original cold owner")
            })?;
            if preseal.issuers.len() != contexts.len()
                || contexts.iter().enumerate().any(|(member, context)| {
                    !Arc::ptr_eq(&preseal.issuers[member], &context.publication_issuer)
                        || context
                            .model_context_preseal
                            .as_ref()
                            .is_none_or(|other| !Arc::ptr_eq(preseal, other))
                })
            {
                return Err(publication_input_error(
                    "model contexts must retain every original owner in its frozen order",
                ));
            }
            return Ok(contexts
                .iter()
                .any(|context| context.codebooks.model_catalogue.is_some()));
        }
        let budget = Self::require_cold_model_contexts(contexts)?;
        let bytes = contexts
            .len()
            .checked_mul(size_of::<Arc<()>>())
            .and_then(|bytes| {
                bytes.checked_add(size_of::<ModelContextPreseal>() + 2 * size_of::<usize>())
            })
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        let reservation = budget.reserve_auxiliary(bytes as u64)?;
        let mut issuers = Vec::new();
        issuers
            .try_reserve_exact(contexts.len())
            .map_err(|error| runtime_error("model context original roster allocation", error))?;
        issuers.extend(
            contexts
                .iter()
                .map(|context| Arc::clone(&context.publication_issuer)),
        );
        let preseal = Arc::new(ModelContextPreseal {
            issuers,
            pending: AtomicBool::new(true),
            _reservation: reservation,
        });
        for context in contexts {
            context.model_context_preseal = Some(Arc::clone(&preseal));
        }
        Ok(false)
    }

    pub fn frozen_model_context(
        &self,
    ) -> Result<Option<SemanticFrozenModelContext>, SemanticTransitionError> {
        self.ensure_quiescent()?;
        Ok(self
            .codebooks
            .model_catalogue
            .as_ref()
            .map(|(catalogue, member)| SemanticFrozenModelContext {
                catalogue: Arc::clone(catalogue),
                member: *member,
            }))
    }

    /// Freeze the complete ordered cold roster before task import, model
    /// allocation, capture or drawing. Unknown retains one shared DMA operation.
    pub fn freeze_model_contexts(
        contexts: &mut [&mut Self],
    ) -> Result<SemanticCatalogueBinding, SemanticTransitionError> {
        Self::freeze_model_contexts_inner(contexts, true)
    }

    /// Freeze an arbitrary ordered cold roster (`N >= 2`) for direct sessions
    /// without requiring legacy evaluation forks or mandatory rule libraries
    /// on members at indices `>= 2`.
    #[cfg(feature = "semantic-policy")]
    pub(crate) fn freeze_direct_model_contexts(
        contexts: &mut [&mut Self],
    ) -> Result<SemanticCatalogueBinding, SemanticTransitionError> {
        Self::freeze_model_contexts_inner(contexts, false)
    }

    fn freeze_model_contexts_inner(
        contexts: &mut [&mut Self],
        require_legacy_eval_fork: bool,
    ) -> Result<SemanticCatalogueBinding, SemanticTransitionError> {
        Self::begin_model_contexts(contexts)?;
        if contexts
            .iter()
            .any(|context| context.codebooks.model_catalogue.is_some())
        {
            let (catalogue, _) =
                contexts[0]
                    .codebooks
                    .model_catalogue
                    .as_ref()
                    .ok_or_else(|| {
                        publication_input_error(
                            "model contexts cannot replace an original cold owner",
                        )
                    })?;
            if catalogue.members.len() != contexts.len()
                || contexts.iter().enumerate().any(|(member, context)| {
                    context
                        .codebooks
                        .model_catalogue
                        .as_ref()
                        .is_none_or(|(other, ordinal)| {
                            !Arc::ptr_eq(catalogue, other)
                                || *ordinal != member
                                || !Arc::ptr_eq(
                                    &catalogue.members[member].issuer,
                                    &context.publication_issuer,
                                )
                        })
                        || !Arc::ptr_eq(
                            &contexts[0].construction_pending,
                            &context.construction_pending,
                        )
                        || match (
                            &contexts[0].construction_codebooks,
                            &context.construction_codebooks,
                        ) {
                            (Some(first), Some(other)) => !Arc::ptr_eq(first, other),
                            _ => true,
                        }
                })
            {
                return Err(publication_input_error(
                    "model contexts must retain every original owner in its frozen order",
                ));
            }
            let binding = catalogue.binding;
            contexts[0].resolve_constructor_codebooks(true)?;
            contexts[0]
                .model_context_preseal
                .as_ref()
                .expect("original cold roster")
                .pending
                .store(false, Ordering::Release);
            return Ok(binding);
        }
        let budget = Self::require_cold_model_contexts(contexts)?;
        if require_legacy_eval_fork {
            for context in contexts.iter().skip(2) {
                context.require_prepared_evaluation_model_context(contexts[1])?;
                if context.rule_library.is_none() {
                    return Err(publication_input_error(
                        "evaluation model context requires its complete frozen rule library",
                    ));
                }
            }
        }
        let common_library = contexts
            .iter()
            .filter_map(|context| context.rule_library.as_ref())
            .next()
            .map(|library| library.digest());
        if contexts
            .iter()
            .filter_map(|context| context.rule_library.as_ref())
            .any(|library| Some(library.digest()) != common_library)
        {
            return Err(publication_input_error(
                "frozen model contexts change the common ordered rule library",
            ));
        }
        let mut template_extents = [0; TEMPLATE_ROLES];
        let mut shared_coefficient_count = 0u64;
        for context in contexts.iter() {
            let local_extents = header_template_extents(|index| context.codebooks.words[index], 0);
            for (extent, local) in template_extents.iter_mut().zip(local_extents) {
                *extent = (*extent).max(local);
            }
            shared_coefficient_count = shared_coefficient_count.max(context.codebooks.words[72]);
        }
        for table in 0..4 {
            let shared_coeffs = if table == 1 {
                shared_coefficient_count
            } else {
                0
            };
            contexts.iter().try_fold(
                1 + template_count(table, &template_extents) + shared_coeffs,
                |total, context| {
                    let words = &context.codebooks.words;
                    let coeffs = if table == 1 { words[72] } else { 0 };
                    words[2 * table + 1]
                        .checked_sub(1 + (words[53 + 2 * table] - words[52 + 2 * table]) + coeffs)
                        .and_then(|count| total.checked_add(count))
                        .filter(|&count| count <= SEMANTIC_CATEGORY_CAPACITY as u64)
                        .ok_or_else(|| {
                            publication_input_error(
                                "immutable model field exceeds the categorical proof domain",
                            )
                        })
                },
            )?;
        }
        let word_count = contexts
            .iter()
            .try_fold(0usize, |count, context| {
                count.checked_add(context.codebooks.words.len())
            })
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        let frame_words = contexts
            .len()
            .checked_mul(FRAME_MEMBER_WORDS + HEADER_WORDS)
            .and_then(|count| count.checked_add(FRAME_HEADER_WORDS))
            .and_then(|count| {
                contexts.iter().try_fold(count, |count, context| {
                    count.checked_add(context.rule_library.as_ref().map_or(0, |library| {
                        library.declaration().len().div_ceil(8) + 25 * library.rules().len()
                    }))
                })
            })
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        let mut projection_words = frame_words
            .checked_add(HEADER_WORDS)
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        for (table, width) in ROW_WIDTHS.into_iter().enumerate() {
            let shared_coeffs = if table == 1 {
                shared_coefficient_count
            } else {
                0
            };
            let count = contexts.iter().try_fold(
                1 + template_count(table, &template_extents) + shared_coeffs,
                |count, context| {
                    let words = &context.codebooks.words;
                    let coeffs = if table == 1 { words[72] } else { 0 };
                    words[2 * table + 1]
                        .checked_sub(1 + (words[53 + 2 * table] - words[52 + 2 * table]) + coeffs)
                        .and_then(|ordinary| count.checked_add(ordinary))
                        .ok_or(SemanticTransitionError::GenerationExhausted)
                },
            )?;
            projection_words = usize::try_from(count)
                .ok()
                .and_then(|count| count.checked_mul(width))
                .and_then(|count| projection_words.checked_add(count))
                .ok_or(SemanticTransitionError::GenerationExhausted)?;
        }
        for context in contexts.iter() {
            projection_words = context
                .codebooks
                .words
                .len()
                .checked_sub(context.codebooks.words[8] as usize / 8)
                .and_then(|count| projection_words.checked_add(count))
                .ok_or(SemanticTransitionError::GenerationExhausted)?;
        }
        // Every recipe, frame, projection and overlapping pinned upload is
        // charged before allocation. The common learned banks are not copied.
        let per_context_bytes = projection_words
            .checked_mul(2 * size_of::<u64>())
            .and_then(|bytes| {
                bytes.checked_add(
                    2 * COMPONENT_COUNT * size_of::<SemanticComponent>()
                        + size_of::<CatalogueMember>()
                        + size_of::<ContextBuffers>()
                        + state_restoration::OriginalDeviceWrite::metadata_allocation_bytes::<u64>(
                        )
                        + state_restoration::OriginalDeviceWrite::metadata_allocation_bytes::<
                            SemanticComponent,
                        >(),
                )
            })
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        let bytes = word_count
            .checked_add(frame_words)
            .and_then(|count| count.checked_mul(size_of::<u64>()))
            .and_then(|bytes| {
                contexts
                    .len()
                    .checked_mul(per_context_bytes)
                    .and_then(|contexts| bytes.checked_add(contexts))
            })
            .and_then(|bytes| {
                bytes.checked_add(
                    size_of::<FrozenModelCatalogue>()
                        + size_of::<OriginalSessionCodebooks>()
                        + 8 * size_of::<usize>(),
                )
            })
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        let bytes = contexts.iter().try_fold(bytes, |bytes, context| {
            context
                .cold_observation_records
                .len()
                .checked_mul(size_of::<u32>())
                .and_then(|extent| bytes.checked_add(extent))
                .ok_or(SemanticTransitionError::GenerationExhausted)
        })?;
        let reservation = budget.reserve_auxiliary(bytes as u64)?;
        // Reserve the canonical encoder's largest temporary before copying any
        // learned payload. Repeated qualifier occurrences remain real bytes.
        let mut payload_bound = 0usize;
        for context in contexts.iter() {
            let admission = context
                .graph
                .admission()
                .ok_or(SemanticTransitionError::NotBound)?;
            for &record in &context.cold_statement_records {
                let statement = admission
                    .records()
                    .records
                    .get(record as usize)
                    .ok_or(SemanticTransitionError::InvalidTaskBank)?;
                let mut bound = 4usize;
                for index in std::iter::once(record).chain(statement.qualifiers.iter().copied()) {
                    let atom = admission
                        .encoded_records
                        .get(index as usize)
                        .ok_or(SemanticTransitionError::InvalidTaskBank)?;
                    bound = bound
                        .checked_add(8)
                        .and_then(|bound| bound.checked_add(atom.bytes.len()))
                        .ok_or(SemanticTransitionError::GenerationExhausted)?;
                }
                payload_bound = payload_bound.max(bound);
            }
        }
        let payload_reservation = budget.reserve_auxiliary(
            payload_bound
                .checked_mul(2)
                .and_then(|bytes| bytes.checked_add(size_of::<Vec<u8>>()))
                .ok_or(SemanticTransitionError::GenerationExhausted)? as u64,
        )?;
        let mut statement_bytes = 0usize;
        for context in contexts.iter() {
            let admission = context
                .graph
                .admission()
                .ok_or(SemanticTransitionError::NotBound)?;
            for &record in &context.cold_statement_records {
                let payload = feedback_statement_payload(
                    admission.records(),
                    &admission.encoded_records,
                    record,
                )?;
                statement_bytes = statement_bytes.max(payload.len());
            }
        }
        SemanticFeedbackSchema::from_statement_lengths([statement_bytes])?;
        drop(payload_reservation);
        let catalogue = FrozenModelCatalogue::new(contexts, statement_bytes, reservation)?;
        let mut buffers = Vec::new();
        buffers
            .try_reserve_exact(contexts.len())
            .map_err(|error| runtime_error("model context buffer roster allocation", error))?;
        for (member, context) in contexts.iter().enumerate() {
            buffers.push(ContextBuffers::allocate(context, &catalogue, member)?);
        }
        let write_count = contexts
            .len()
            .checked_mul(2)
            .ok_or(SemanticTransitionError::GenerationExhausted)?;
        let mut writes = Vec::new();
        writes
            .try_reserve_exact(write_count)
            .map_err(|error| runtime_error("model context upload roster allocation", error))?;
        for buffers in &buffers {
            writes.push(state_restoration::OriginalDeviceWrite::new_with_owner(
                &contexts[0].stream,
                &buffers.words,
                buffers.codebooks.view(),
                true,
                Some(Arc::clone(&catalogue._reservation)),
            )?);
            writes.push(state_restoration::OriginalDeviceWrite::new_with_owner(
                &contexts[0].stream,
                &buffers.components,
                buffers.device_components.view(),
                true,
                Some(Arc::clone(&catalogue._reservation)),
            )?);
        }
        let original = Arc::new(Mutex::new(OriginalSessionCodebooks {
            writes,
            cursor: 0,
            poisoned: false,
            complete: false,
            retired: false,
            _model_catalogue: Some(Arc::clone(&catalogue)),
        }));
        let pending = Arc::new(AtomicBool::new(true));
        let binding = catalogue.binding;
        // Install every actual owner before the first effect. All Sessions stay
        // unusable until the one shared original upload ledger is complete.
        for (member, (context, buffers)) in contexts.iter_mut().zip(buffers).enumerate() {
            buffers.install(context, Arc::clone(&catalogue), member);
            context.construction_codebooks = Some(Arc::clone(&original));
            context.construction_pending = Arc::clone(&pending);
        }
        contexts[0].resolve_constructor_codebooks(true)?;
        contexts[0]
            .model_context_preseal
            .as_ref()
            .expect("original cold roster")
            .pending
            .store(false, Ordering::Release);
        Ok(binding)
    }

    /// Whether this exact ordered roster can resolve an entered original upload
    /// with unknown completion. Known refusal cannot create a retry loop merely
    /// because installation retained the original catalogue/allocations.
    pub fn model_contexts_pending(contexts: &[&Self]) -> bool {
        let Some(first) = contexts.first() else {
            return false;
        };
        let Some(preseal) = &first.model_context_preseal else {
            return false;
        };
        if !preseal.requires_roster(contexts)
            || contexts.iter().any(|context| {
                context
                    .model_context_preseal
                    .as_ref()
                    .is_none_or(|other| !Arc::ptr_eq(preseal, other))
            })
            || !preseal.pending.load(Ordering::Acquire)
        {
            return false;
        }
        if first.codebooks.model_catalogue.is_none() {
            return contexts.iter().any(|context| {
                context.construction_pending.load(Ordering::Acquire)
                    && context
                        .construction_codebooks
                        .as_ref()
                        .is_some_and(|owner| {
                            owner.lock().is_ok_and(|original| {
                                !original.complete
                                    && !original.retired
                                    && original
                                        .writes
                                        .get(original.cursor)
                                        .is_some_and(|write| write.completion_pending())
                            })
                        })
            });
        }
        let Some((catalogue, 0)) = &first.codebooks.model_catalogue else {
            return false;
        };
        catalogue.members.len() == contexts.len()
            && contexts.iter().enumerate().all(|(member, context)| {
                matches!(&context.codebooks.model_catalogue,
                    Some((other, ordinal)) if Arc::ptr_eq(catalogue, other) && *ordinal == member)
                    && Arc::ptr_eq(
                        &catalogue.members[member].issuer,
                        &context.publication_issuer,
                    )
                    && Arc::ptr_eq(&first.construction_pending, &context.construction_pending)
                    && match (
                        &first.construction_codebooks,
                        &context.construction_codebooks,
                    ) {
                        (Some(first), Some(other)) => Arc::ptr_eq(first, other),
                        _ => false,
                    }
            })
            && first.construction_pending.load(Ordering::Acquire)
            && first.construction_codebooks.as_ref().is_some_and(|owner| {
                owner.lock().is_ok_and(|original| {
                    !original.complete
                        && !original.retired
                        && original
                            .writes
                            .get(original.cursor)
                            .is_some_and(|write| write.completion_pending())
                })
            })
    }

    /// Model row identity is distinct from this context's authenticated bytes.
    pub fn model_catalogue_binding(&self) -> SemanticCatalogueBinding {
        self.codebooks
            .model_catalogue
            .as_ref()
            .map_or(self.codebooks.binding, |(catalogue, _)| catalogue.binding)
    }

    pub fn feedback_schema(&self) -> Result<SemanticFeedbackSchema, SemanticTransitionError> {
        let mut schema = SemanticFeedbackSchema::new(self.feedback_statement_bytes()?)?;
        if let Some((catalogue, _)) = &self.codebooks.model_catalogue {
            if schema.statement_bytes > catalogue.statement_bytes {
                return Err(publication_input_error(
                    "task feedback exceeds its original immutable model domain",
                ));
            }
            schema = SemanticFeedbackSchema::from_statement_lengths([catalogue.statement_bytes])?;
        }
        Ok(schema)
    }
}
