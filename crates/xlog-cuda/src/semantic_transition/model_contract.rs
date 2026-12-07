//! Authenticated host model contracts of acquired publication readers.

use super::*;

pub(super) const MODEL_SCHEMA_V3_LEAF_BYTES: usize = 32768;

impl SemanticModelContractLayout {
    /// Compute the canonical 32-byte schema digest for this contract layout's
    /// selected `schema_digest_mode` (`0` = linear SHA-256 `v2`, `1` = parallel
    /// 32 KiB Merkle SHA-256 `v3`).
    pub fn schema_digest(self, schema: &[u8]) -> Result<[u8; 32], SemanticTransitionError> {
        compute_model_schema_digest(schema, self.schema_digest_mode)
    }

    /// Derive the canonical 32-byte model identity binding `schema_digest`,
    /// `model_generation`, and `original_instance` under the layout's profile.
    pub fn model_identity(
        self,
        schema_digest: [u8; 32],
        model_generation: u64,
        original_instance: Identity256,
    ) -> Result<[u8; 32], SemanticTransitionError> {
        compute_model_identity(
            schema_digest,
            model_generation.to_le_bytes(),
            original_instance,
            self.schema_digest_mode,
        )
    }
}

fn v3_header_block(domain: &[u8], field0: u64, field1: u64) -> [u8; 64] {
    debug_assert!(domain.len() <= 48);
    let mut block = [0u8; 64];
    block[..domain.len()].copy_from_slice(domain);
    block[48..56].copy_from_slice(&field0.to_le_bytes());
    block[56..64].copy_from_slice(&field1.to_le_bytes());
    block
}

pub(super) fn compute_model_schema_digest(
    schema: &[u8],
    mode: u64,
) -> Result<[u8; 32], SemanticTransitionError> {
    match mode {
        0 => Ok(Sha256::digest(schema).into()),
        1 => {
            if schema.is_empty() {
                return Err(SemanticTransitionError::ObservationMismatch);
            }
            let mut root = Sha256::new();
            root.update(v3_header_block(
                b"xlog.semantic.model-schema-root.v3\0",
                schema.len() as u64,
                MODEL_SCHEMA_V3_LEAF_BYTES as u64,
            ));
            for (leaf_idx, chunk) in schema.chunks(MODEL_SCHEMA_V3_LEAF_BYTES).enumerate() {
                let mut leaf = Sha256::new();
                leaf.update(v3_header_block(
                    b"xlog.semantic.model-schema-leaf.v3\0",
                    leaf_idx as u64,
                    chunk.len() as u64,
                ));
                leaf.update(chunk);
                let leaf_digest: [u8; 32] = leaf.finalize().into();
                root.update(leaf_digest);
            }
            Ok(root.finalize().into())
        }
        _ => Err(SemanticTransitionError::ObservationMismatch),
    }
}

pub(super) fn compute_model_identity(
    schema_digest: [u8; 32],
    generation: [u8; 8],
    original_instance: Identity256,
    mode: u64,
) -> Result<[u8; 32], SemanticTransitionError> {
    let domain: &[u8] = match mode {
        0 => b"xlog.semantic.model-identity.v2\0",
        1 => b"xlog.semantic.model-identity.v3\0",
        _ => return Err(SemanticTransitionError::ObservationMismatch),
    };
    let mut identity = Sha256::new();
    identity.update(domain);
    identity.update(schema_digest);
    identity.update(generation);
    identity.update(original_instance.as_bytes());
    Ok(identity.finalize().into())
}

impl SemanticTransitionSession {
    /// Return the complete structural contract of this actual acquired parent.
    ///
    /// The finalizer projects structural schema, generation and origin identity
    /// from the acquired header. This
    /// performs no device read and grants neither numerical nor import access.
    pub fn published_model_contract_metadata(
        &self,
        lease: &SemanticPublishedLease,
    ) -> Result<(Vec<u8>, SemanticModelContractLayout), SemanticTransitionError> {
        self.checked_reader(lease)?;
        let header = lease.model_context_header()?;
        let storage = self
            .publication
            .as_ref()
            .ok_or(SemanticTransitionError::NotBound)?;
        let range = *lease
            .directory
            .iter()
            .find(|range| (range.role, range.index) == (SemanticStateRole::ModelContract as u64, 0))
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        let allocation = storage
            .allocations
            .get(range.storage_slot as usize)
            .ok_or(SemanticTransitionError::ObservationMismatch)?;
        let layout = storage.contract_value.model_contract_layout;
        let original = &storage.model_contract_record;
        if storage.instance != header.instance
            || storage.contract_value.abi != 1
            || storage.contract_value.model_generation == 0
            || header.model_generation < storage.contract_value.model_generation
            || header.model_generation > u64::from(u32::MAX)
            || header.range_count != lease.directory.len() as u64
            || range.generation != 1
            || range.logical_begin != 0
            || range.logical_end != 0
            || range.length_bytes != original.len() as u64
            || range
                .offset_bytes
                .checked_add(range.length_bytes)
                .is_none_or(|end| end > allocation.len() as u64)
            || storage.model_memory.digest(&storage.layouts)? != header.model_geometry_digest
        {
            return Err(SemanticTransitionError::ObservationMismatch);
        }
        layout.validate(range.length_bytes)?;
        let max_schema = if layout.schema_digest_mode == 1 {
            u64::MAX / 8 - 64
        } else {
            u64::MAX / 8
        };
        if layout.schema_bytes > max_schema {
            return Err(SemanticTransitionError::ObservationMismatch);
        }

        let mut bytes = original.to_vec();
        let schema_begin = layout.schema_begin as usize;
        let schema_end = schema_begin + layout.schema_bytes as usize;
        let schema_digest = compute_model_schema_digest(
            &bytes[schema_begin..schema_end],
            layout.schema_digest_mode,
        )?;
        let generation = header.model_generation.to_le_bytes();
        let identity = compute_model_identity(
            schema_digest,
            generation,
            header.original_instance,
            layout.schema_digest_mode,
        )?;
        for (offset, value) in [
            (layout.schema_digest_offset, schema_digest.as_slice()),
            (layout.generation_offset, generation.as_slice()),
            (layout.identity_offset, identity.as_slice()),
        ] {
            let begin = offset as usize;
            bytes[begin..begin + value.len()].copy_from_slice(value);
        }
        let record = PublicationMaterialRange {
            range,
            capacity: allocation.len(),
            bytes,
        };
        Ok((record.bytes, layout))
    }
}
