use anyhow::Result;
use byteorder::{BigEndian, ByteOrder};
use chrono::{DateTime, Utc};
use log::{debug, info};
use pgp::{
    composed::{key::SecretKeyParamsBuilder, KeyDetails, KeyType},
    crypto::{
        ecc_curve::ECCCurve, hash::HashAlgorithm, public_key::PublicKeyAlgorithm,
        sym::SymmetricKeyAlgorithm,
    },
    packet::{self, KeyFlags, UserId},
    ser::Serialize,
    types::{
        CompressionAlgorithm, KeyVersion, PublicKeyTrait, PublicParams, SecretKeyTrait,
        SecretParams, Version,
    },
    Deserializable, SecretKey, SecretSubkey, SignedSecretKey, SubkeyParamsBuilder,
};
use rand::{CryptoRng, Rng};
use smallvec::{smallvec, SmallVec};

use crate::ARGS;

use super::{CipherSuite, HashPattern};

fn preferred_sym_algs() -> SmallVec<[SymmetricKeyAlgorithm; 8]> {
    smallvec![
        SymmetricKeyAlgorithm::AES256,
        SymmetricKeyAlgorithm::AES192,
        SymmetricKeyAlgorithm::AES128,
    ]
}

fn preferred_hash_algs() -> SmallVec<[HashAlgorithm; 8]> {
    smallvec![
        HashAlgorithm::SHA2_512,
        HashAlgorithm::SHA2_384,
        HashAlgorithm::SHA2_256,
        HashAlgorithm::SHA2_224,
    ]
}

fn preferred_comp_algs() -> SmallVec<[CompressionAlgorithm; 8]> {
    smallvec![
        CompressionAlgorithm::ZLIB,
        CompressionAlgorithm::BZip2,
        CompressionAlgorithm::ZIP,
        CompressionAlgorithm::Uncompressed,
    ]
}

fn build_v4_hashdata(
    created_at: u32,
    algorithm: PublicKeyAlgorithm,
    public_params: &PublicParams,
) -> Vec<u8> {
    let mut hashdata = vec![0x99, 0, 0, 0x04, 0, 0, 0, 0];
    BigEndian::write_u32(&mut hashdata[4..8], created_at);
    hashdata.push(algorithm.into());
    public_params.to_writer(&mut hashdata).unwrap();
    let packet_len = (hashdata.len() - 3) as u16;
    BigEndian::write_u16(&mut hashdata[1..3], packet_len);
    hashdata
}

/// Get the data used to calculate the fingerprint of a private key
fn build_secret_key_hashdata(secret_key: impl SecretKeyTrait) -> Vec<u8> {
    build_v4_hashdata(
        secret_key.created_at().timestamp() as u32,
        secret_key.algorithm(),
        secret_key.public_params(),
    )
}

fn cipher_suite_spec(cipher_suite: CipherSuite) -> (KeyType, Option<KeyType>, bool) {
    match cipher_suite {
        CipherSuite::Ed25519 => (KeyType::EdDSALegacy, Some(KeyType::ECDH(ECCCurve::Curve25519)), false),
        CipherSuite::Cv25519 => (KeyType::EdDSALegacy, Some(KeyType::ECDH(ECCCurve::Curve25519)), true),
        CipherSuite::EcdsaP256 => (KeyType::ECDSA(ECCCurve::P256), Some(KeyType::ECDH(ECCCurve::P256)), false),
        CipherSuite::EcdhP256 => (KeyType::ECDSA(ECCCurve::P256), Some(KeyType::ECDH(ECCCurve::P256)), true),
        CipherSuite::EcdsaP384 => (KeyType::ECDSA(ECCCurve::P384), Some(KeyType::ECDH(ECCCurve::P384)), false),
        CipherSuite::EcdhP384 => (KeyType::ECDSA(ECCCurve::P384), Some(KeyType::ECDH(ECCCurve::P384)), true),
        CipherSuite::EcdsaP521 => (KeyType::ECDSA(ECCCurve::P521), Some(KeyType::ECDH(ECCCurve::P521)), false),
        CipherSuite::EcdhP521 => (KeyType::ECDSA(ECCCurve::P521), Some(KeyType::ECDH(ECCCurve::P521)), true),
        CipherSuite::RSA2048 => (KeyType::Rsa(2048), None, false),
        CipherSuite::RSA3072 => (KeyType::Rsa(3072), None, false),
        CipherSuite::RSA4096 => (KeyType::Rsa(4096), None, false),
    }
}

/// Candidate held in memory while GPU searches timestamps.
/// Defers companion key generation and OpenPGP self-signing until a match is found.
pub struct VanityCandidate {
    pub cipher_suite: CipherSuite,
    pub user_id: String,
    pub target_key_type: KeyType,
    pub is_subkey_target: bool,
    pub created_at: u32,
    pub public_params: PublicParams,
    pub secret_params: SecretParams,
}

impl VanityCandidate {
    pub fn new(
        cipher_suite: CipherSuite,
        user_id: String,
        created_at: u32,
        mut rng: impl Rng + CryptoRng,
    ) -> Self {
        let (primary_type, subkey_type_opt, is_subkey_target) = cipher_suite_spec(cipher_suite);
        let target_key_type = if is_subkey_target {
            subkey_type_opt.expect("Subkey target suite must have a subkey type")
        } else {
            primary_type
        };
        let (public_params, secret_params) = target_key_type.generate(&mut rng).unwrap();
        Self {
            cipher_suite,
            user_id,
            target_key_type,
            is_subkey_target,
            created_at,
            public_params,
            secret_params,
        }
    }

    pub fn hashdata(&self) -> Vec<u8> {
        build_v4_hashdata(
            self.created_at,
            self.target_key_type.to_alg(),
            &self.public_params,
        )
    }

    pub fn finalize(self, timestamp: u32, mut rng: impl Rng + CryptoRng) -> VanitySecretKey {
        let dt = DateTime::<Utc>::from_timestamp(timestamp as i64, 0)
            .expect("Invalid OpenPGP v4 timestamp");

        let (primary_type, subkey_type_opt, is_subkey_target) =
            cipher_suite_spec(self.cipher_suite);

        let (primary_pub, primary_sec, subkey_pair) = if is_subkey_target {
            let (prim_pub, prim_sec) = primary_type.generate(&mut rng).unwrap();
            (
                prim_pub,
                prim_sec,
                Some((
                    subkey_type_opt.unwrap(),
                    self.public_params,
                    self.secret_params,
                )),
            )
        } else {
            let sub_pair = subkey_type_opt.map(|sk_type| {
                let (sub_pub, sub_sec) = sk_type.generate(&mut rng).unwrap();
                (sk_type, sub_pub, sub_sec)
            });
            (self.public_params, self.secret_params, sub_pair)
        };

        let primary_packet = packet::SecretKey::new(
            packet::PublicKey::new(
                Version::default(),
                KeyVersion::V4,
                primary_type.to_alg(),
                dt,
                None,
                primary_pub,
            )
            .unwrap(),
            primary_sec,
        );

        let mut primary_flags = KeyFlags::default();
        primary_flags.set_certify(true);
        primary_flags.set_sign(true);
        if matches!(
            self.cipher_suite,
            CipherSuite::RSA2048 | CipherSuite::RSA3072 | CipherSuite::RSA4096
        ) {
            primary_flags.set_encrypt_comms(true);
            primary_flags.set_encrypt_storage(true);
        }

        let details = KeyDetails::new(
            UserId::from_str(Version::default(), &self.user_id),
            vec![],
            vec![],
            primary_flags,
            preferred_sym_algs(),
            preferred_hash_algs(),
            preferred_comp_algs(),
            smallvec![],
            None,
        );

        let mut secret_subkeys = vec![];
        if let Some((sub_type, sub_pub, sub_sec)) = subkey_pair {
            let sub_packet = packet::SecretSubkey::new(
                packet::PublicSubkey::new(
                    Version::default(),
                    KeyVersion::V4,
                    sub_type.to_alg(),
                    dt,
                    None,
                    sub_pub,
                )
                .unwrap(),
                sub_sec,
            );
            let mut subkey_flags = KeyFlags::default();
            subkey_flags.set_encrypt_storage(true);
            subkey_flags.set_encrypt_comms(true);
            secret_subkeys.push(SecretSubkey::new(sub_packet, subkey_flags));
        }

        let secret_key = SecretKey::new(primary_packet, details, vec![], secret_subkeys)
            .sign(&mut rng, String::new)
            .unwrap();
        assert_eq!(secret_key.version(), KeyVersion::V4);

        VanitySecretKey {
            cipher_suite: self.cipher_suite,
            secret_key,
        }
    }
}

pub struct VanitySecretKey {
    pub cipher_suite: CipherSuite,
    pub secret_key: SignedSecretKey,
}

impl VanitySecretKey {
    pub fn new(cipher_suite: CipherSuite, user_id: String, mut rng: impl Rng + CryptoRng) -> Self {
        let mut secret_key_params_builder = SecretKeyParamsBuilder::default();
        secret_key_params_builder
            .preferred_symmetric_algorithms(preferred_sym_algs())
            .preferred_hash_algorithms(preferred_hash_algs())
            .preferred_compression_algorithms(preferred_comp_algs())
            .can_certify(true)
            .can_sign(true)
            .primary_user_id(user_id);

        match cipher_suite {
            CipherSuite::Cv25519 | CipherSuite::Ed25519 => {
                let mut subkey_params_builder = SubkeyParamsBuilder::default();
                subkey_params_builder
                    .key_type(KeyType::ECDH(ECCCurve::Curve25519))
                    .can_encrypt(true);
                secret_key_params_builder
                    .key_type(KeyType::EdDSALegacy)
                    .subkey(subkey_params_builder.build().unwrap());
            }
            CipherSuite::EcdhP256
            | CipherSuite::EcdsaP256
            | CipherSuite::EcdhP384
            | CipherSuite::EcdsaP384
            | CipherSuite::EcdhP521
            | CipherSuite::EcdsaP521 => {
                let curve = match cipher_suite {
                    CipherSuite::EcdhP256 | CipherSuite::EcdsaP256 => ECCCurve::P256,
                    CipherSuite::EcdhP384 | CipherSuite::EcdsaP384 => ECCCurve::P384,
                    CipherSuite::EcdhP521 | CipherSuite::EcdsaP521 => ECCCurve::P521,
                    _ => unreachable!(),
                };
                let mut subkey_params_builder = SubkeyParamsBuilder::default();
                subkey_params_builder
                    .key_type(KeyType::ECDH(curve.clone()))
                    .can_encrypt(true);
                secret_key_params_builder
                    .key_type(KeyType::ECDSA(curve.clone()))
                    .subkey(subkey_params_builder.build().unwrap());
            }
            CipherSuite::RSA2048 | CipherSuite::RSA3072 | CipherSuite::RSA4096 => {
                let bits = match cipher_suite {
                    CipherSuite::RSA2048 => 2048,
                    CipherSuite::RSA3072 => 3072,
                    CipherSuite::RSA4096 => 4096,
                    _ => unreachable!(),
                };
                secret_key_params_builder
                    .key_type(KeyType::Rsa(bits))
                    .can_encrypt(true);
            }
        }

        let secret_key_params = secret_key_params_builder.build().unwrap();
        let secret_key = secret_key_params
            .generate(&mut rng)
            .unwrap()
            .sign(&mut rng, String::new)
            .unwrap();
        assert_eq!(secret_key.version(), KeyVersion::V4);

        Self {
            cipher_suite,
            secret_key,
        }
    }

    pub fn edit_timestamp(&mut self, timestamp: u32, mut rng: impl Rng + CryptoRng) {
        // RFC 9580 - OpenPGP
        // 4. Packet Syntax
        // https://datatracker.ietf.org/doc/html/rfc9580#name-packet-syntax
        let mut secret_key_bytes = self.secret_key.to_bytes().unwrap();
        let mut packet_read_pos: usize = 0;
        while packet_read_pos < secret_key_bytes.len() {
            let cipher_type_byte = secret_key_bytes[packet_read_pos];
            debug!("cipher_type_byte = {:#04X}", cipher_type_byte);
            packet_read_pos += 1;
            let (size, size_length) = match cipher_type_byte >> 6 {
                0b10 => match cipher_type_byte & 0b00000011 {
                    0 => (secret_key_bytes[packet_read_pos] as usize, 1),
                    1 => (
                        BigEndian::read_u16(&secret_key_bytes[packet_read_pos..packet_read_pos + 2])
                            as usize,
                        2,
                    ),
                    2 => (
                        BigEndian::read_u32(&secret_key_bytes[packet_read_pos..packet_read_pos + 4])
                            as usize,
                        4,
                    ),
                    3 => unimplemented!("Indeterminate length"),
                    _ => unreachable!(),
                },
                0b11 => match secret_key_bytes[packet_read_pos] {
                    x if x < 192 => (secret_key_bytes[packet_read_pos] as usize, 1),
                    x if x < 224 => (
                        (((secret_key_bytes[packet_read_pos] - 192) as usize) << 8)
                            + (secret_key_bytes[packet_read_pos + 1] as usize)
                            + 192,
                        2,
                    ),
                    255 => (
                        BigEndian::read_u32(
                            &secret_key_bytes[packet_read_pos + 1..packet_read_pos + 5],
                        ) as usize,
                        5,
                    ),
                    _ => unimplemented!("Partial body length"),
                },
                _ => unreachable!(),
            };
            debug!("size = {size}, size_length = {size_length}");
            packet_read_pos += size_length;
            let packet_type = match cipher_type_byte >> 6 {
                0b10 => (cipher_type_byte & 0b00111100) >> 2,
                0b11 => cipher_type_byte & 0b00111111,
                _ => unreachable!(),
            };
            debug!("packet_type = {packet_type:#04X}");
            // 0x05 => Secret-Key Packet
            // 0x07 => Secret-Subkey Packet
            if [0x05, 0x07].contains(&packet_type) {
                BigEndian::write_u32(
                    &mut secret_key_bytes[packet_read_pos + 1..packet_read_pos + 5],
                    timestamp,
                );
            }
            packet_read_pos += size;
        }

        // The signature of this key is invalid because only the timestamp is modified
        let edited_key = SignedSecretKey::from_bytes(&secret_key_bytes[..]).unwrap();

        // Re-sign the key
        let mut subkey_flags = KeyFlags::default();
        subkey_flags.set_encrypt_storage(true);
        subkey_flags.set_encrypt_comms(true);
        self.secret_key = SecretKey::new(
            edited_key.primary_key,
            edited_key.details.as_unsigned(),
            edited_key
                .public_subkeys
                .iter()
                .map(|e| e.as_unsigned())
                .collect(),
            edited_key
                .secret_subkeys
                .iter()
                .map(|e| SecretSubkey::new(e.key.clone(), subkey_flags))
                .collect(),
        )
        .sign(&mut rng, String::new)
        .unwrap();
    }

    pub fn hashdata(&self) -> Vec<u8> {
        match self.cipher_suite {
            CipherSuite::Ed25519
            | CipherSuite::EcdsaP256
            | CipherSuite::EcdsaP384
            | CipherSuite::EcdsaP521
            | CipherSuite::RSA2048
            | CipherSuite::RSA3072
            | CipherSuite::RSA4096 => build_secret_key_hashdata(&self.secret_key),
            CipherSuite::Cv25519
            | CipherSuite::EcdhP256
            | CipherSuite::EcdhP384
            | CipherSuite::EcdhP521 => {
                build_secret_key_hashdata(&self.secret_key.secret_subkeys[0])
            }
        }
    }

    pub fn to_armored_string(&self) -> Result<String> {
        Ok(self
            .secret_key
            .to_armored_string(pgp::ArmorOptions::default())?)
    }

    pub fn check_pattern(&self, pattern: &HashPattern) -> bool {
        if pattern.is_match(self.secret_key.fingerprint().as_bytes()) {
            return true;
        }

        for subkey in &self.secret_key.secret_subkeys {
            if pattern.is_match(subkey.fingerprint().as_bytes()) {
                return true;
            }
        }

        false
    }

    pub fn log_state(&self) {
        if ARGS.no_secret_key_logging {
            info!("Get a vanity key!");
        } else {
            info!(
                "Get a vanity key: \n{}",
                self.to_armored_string().unwrap_or_default()
            );
        }
        info!(
            "Created at: {} ({})",
            self.secret_key
                .created_at()
                .to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
            self.secret_key.created_at().timestamp(),
        );
        info!(
            "Fingerprint #0: {}",
            hex::encode_upper(self.secret_key.fingerprint().as_bytes())
        );
        for (i, subkey) in self.secret_key.secret_subkeys.iter().enumerate() {
            info!(
                "Fingerprint #{}: {}",
                i + 1,
                hex::encode_upper(subkey.fingerprint().as_bytes())
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::thread_rng;

    #[test]
    fn primary_candidate_hashdata_matches_finalized_key() {
        let mut rng = thread_rng();
        let initial_ts = 1_790_000_000u32;
        let hit_ts = 1_785_123_456u32;
        let candidate = VanityCandidate::new(
            CipherSuite::Ed25519,
            "Test <test@example.com>".to_string(),
            initial_ts,
            &mut rng,
        );
        let mut expected_hashdata = candidate.hashdata();
        BigEndian::write_u32(&mut expected_hashdata[4..8], hit_ts);

        let finalized = candidate.finalize(hit_ts, &mut rng);
        assert_eq!(
            build_secret_key_hashdata(&finalized.secret_key),
            expected_hashdata
        );
        assert_eq!(finalized.secret_key.created_at().timestamp(), hit_ts as i64);
        assert_eq!(finalized.secret_key.secret_subkeys.len(), 1);
        assert!(finalized.to_armored_string().is_ok());
    }

    #[test]
    fn cv25519_candidate_hashdata_matches_finalized_subkey() {
        let mut rng = thread_rng();
        let initial_ts = 1_790_000_000u32;
        let hit_ts = 1_785_123_456u32;
        let candidate = VanityCandidate::new(
            CipherSuite::Cv25519,
            "Test <test@example.com>".to_string(),
            initial_ts,
            &mut rng,
        );
        let mut expected_hashdata = candidate.hashdata();
        BigEndian::write_u32(&mut expected_hashdata[4..8], hit_ts);

        let finalized = candidate.finalize(hit_ts, &mut rng);
        assert_eq!(finalized.secret_key.secret_subkeys.len(), 1);
        assert_eq!(
            build_secret_key_hashdata(&finalized.secret_key.secret_subkeys[0]),
            expected_hashdata
        );
        assert_eq!(
            finalized.secret_key.secret_subkeys[0].created_at().timestamp(),
            hit_ts as i64
        );
        assert!(finalized.to_armored_string().is_ok());
    }
}
