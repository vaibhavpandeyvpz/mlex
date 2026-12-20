//! Opt-in local checkpoints. Never deserialize arbitrary MLX graphs. Store
//! only evaluated, contiguous activations and a digest of the exact token IDs.
//! Callers own the private directory. Checksums detect corruption, not forgery.
use std::fs::{self, File};
use std::io::{self, BufReader, Read, Seek, Write};
use std::path::Path;

use crate::error::{check, Error, Result};
use crate::generate::GenerationControl;
use crate::models::cache::LayerCache;
use crate::{ops, stream, sys, Array, Dtype};

pub(crate) type ModelKey = [u8; 32];
const MAGIC: &[u8; 8] = b"MLEXKV01";
const LIMIT: u64 = 2 * 1024 * 1024 * 1024;

fn invalid() -> Error {
    Error::Model("invalid prompt snapshot".into())
}

// Compute once when loading the weights. A model directory may contain
// unrelated snapshot files, so only consider checkpoint inputs.
pub(crate) fn model_key(dir: &Path) -> io::Result<ModelKey> {
    let mut hash = blake3::Hasher::new();
    hash.update(env!("CARGO_PKG_VERSION").as_bytes());
    let mut files = Vec::new();
    for entry in fs::read_dir(dir.canonicalize()?)? {
        let file = entry?.path();
        if matches!(
            file.extension().and_then(|s| s.to_str()),
            Some("json" | "safetensors" | "jinja")
        ) {
            files.push(file);
        }
    }
    files.sort();
    for file in files {
        let meta = file.metadata()?;
        hash.update(file.as_os_str().as_encoded_bytes());
        hash.update(&meta.len().to_le_bytes());
        hash.update(
            &meta
                .modified()?
                .duration_since(std::time::UNIX_EPOCH)
                .map_err(io::Error::other)?
                .as_nanos()
                .to_le_bytes(),
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            hash.update(&meta.ino().to_le_bytes());
            hash.update(&meta.ctime().to_le_bytes());
            hash.update(&meta.ctime_nsec().to_le_bytes());
        }
    }
    Ok(*hash.finalize().as_bytes())
}

fn prefix(ids: &[u32]) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    for id in ids {
        hash.update(&id.to_le_bytes());
    }
    *hash.finalize().as_bytes()
}

fn kind(layer: &LayerCache) -> u8 {
    match layer {
        LayerCache::Attention(_) => 1,
        LayerCache::GatedDelta(_) => 2,
        LayerCache::Dhara(_) => 3,
    }
}

// mlx_view reinterprets the last dimension without converting the values.
// This preserves BF16/FP16 and recurrent FP32 state bit-for-bit.
fn view(array: &Array, dtype: Dtype) -> Result<Array> {
    let mut output = Array::from_raw(Array::new_handle());
    unsafe {
        check(sys::mlx_view(
            &mut output.raw,
            array.raw,
            dtype.to_raw(),
            stream::stream(),
        ))?;
    }
    Ok(output)
}

fn read<const N: usize>(input: &mut impl Read) -> Result<[u8; N]> {
    let mut data = [0; N];
    input.read_exact(&mut data)?;
    Ok(data)
}

fn valid_path(path: &Path) -> bool {
    path.extension().is_some_and(|ext| ext == "mlexkv")
}

pub(crate) fn save(
    path: &Path,
    key: &ModelKey,
    ids: &[u32],
    layers: &[LayerCache],
    control: GenerationControl<'_>,
) -> Result<()> {
    if !valid_path(path) || ids.is_empty() || control.stopped() {
        return Err(invalid());
    }
    // Reject oversized states before materializing or writing any layer.
    let bytes = layers
        .iter()
        .flat_map(LayerCache::arrays)
        .flatten()
        .fold(0u64, |total, array| {
            total.saturating_add(unsafe { sys::mlx_array_nbytes(array.raw) } as u64)
        });
    if bytes >= LIMIT {
        return Err(invalid());
    }
    let mut tmp = tempfile::NamedTempFile::new_in(path.parent().ok_or_else(invalid)?)?;
    let mut hash = blake3::Hasher::new();
    let mut size = 32u64;
    let mut put = |data: &[u8]| -> Result<()> {
        size += data.len() as u64;
        if size > LIMIT || control.stopped() {
            return Err(invalid());
        }
        tmp.write_all(data)?;
        hash.update(data);
        Ok(())
    };
    put(MAGIC)?;
    put(key)?;
    put(&(ids.len() as u64).to_le_bytes())?;
    put(&prefix(ids))?;
    for layer in layers {
        put(&[kind(layer)])?;
        for slot in layer.arrays() {
            let Some(array) = slot else {
                put(&[0])?;
                continue;
            };
            let tag = match array.dtype() {
                Dtype::Float16 => 1,
                Dtype::BFloat16 => 2,
                Dtype::Float32 => 3,
                _ => return Err(invalid()),
            };
            let shape = array.shape();
            if !(1..=4).contains(&shape.len()) || shape.iter().any(|d| *d <= 0) {
                return Err(invalid());
            }
            put(&[tag, shape.len() as u8])?;
            for d in shape {
                put(&d.to_le_bytes())?;
            }
            let bytes = view(&ops::contiguous(array)?, Dtype::UInt8)?;
            bytes.eval()?;
            // SAFETY: the evaluated, contiguous u8 view owns the data
            // throughout this synchronous write. Its dimensions are nonzero.
            unsafe {
                let ptr = sys::mlx_array_data_uint8(bytes.raw);
                if ptr.is_null() {
                    return Err(invalid());
                }
                put(std::slice::from_raw_parts(ptr, bytes.size()))?;
            }
        }
    }
    tmp.write_all(hash.finalize().as_bytes())?;
    if control.stopped() {
        return Err(invalid());
    }
    tmp.persist(path).map_err(|e| e.error)?;
    Ok(())
}

pub(crate) fn restore(
    path: &Path,
    key: &ModelKey,
    ids: &[u32],
    layers: &mut [LayerCache],
    control: GenerationControl<'_>,
) -> Result<usize> {
    if !valid_path(path) || !path.symlink_metadata()?.is_file() {
        return Err(invalid());
    }
    let mut file = File::open(path)?;
    let size = file.metadata()?.len();
    if !(112..=LIMIT).contains(&size) {
        return Err(invalid());
    }
    let header = read::<80>(&mut file)?;
    let length = u64::from_le_bytes(header[40..48].try_into().unwrap()) as usize;
    if &header[..8] != MAGIC
        || &header[8..40] != key
        || length == 0
        || length >= ids.len()
        || header[48..] != prefix(&ids[..length])
    {
        return Err(invalid());
    }
    // Verify the entire payload before any allocation based on tensor shapes.
    let mut hash = blake3::Hasher::new();
    hash.update(&header);
    let mut left = size - 112;
    let mut buf = vec![0; 256 * 1024];
    while left > 0 {
        if control.stopped() {
            return Err(invalid());
        }
        let n = buf.len().min(left as usize);
        file.read_exact(&mut buf[..n])?;
        hash.update(&buf[..n]);
        left -= n as u64;
    }
    if read::<32>(&mut file)? != *hash.finalize().as_bytes() {
        return Err(invalid());
    }
    file.seek(io::SeekFrom::Start(80))?;
    let mut input = BufReader::new(file);
    let mut restored = layers.to_vec();
    for layer in &mut restored {
        if read::<1>(&mut input)? != [kind(layer)] {
            return Err(invalid());
        }
        for slot in layer.arrays_mut() {
            if control.stopped() {
                return Err(invalid());
            }
            let (dtype, width) = match read::<1>(&mut input)?[0] {
                0 => {
                    *slot = None;
                    continue;
                }
                1 => (Dtype::Float16, 2),
                2 => (Dtype::BFloat16, 2),
                3 => (Dtype::Float32, 4),
                _ => return Err(invalid()),
            };
            let rank = read::<1>(&mut input)?[0];
            if !(1..=4).contains(&rank) {
                return Err(invalid());
            }
            let mut shape = vec![0i32; rank as usize];
            for dim in &mut shape {
                *dim = i32::from_le_bytes(read(&mut input)?);
                if *dim <= 0 {
                    return Err(invalid());
                }
            }
            let last = shape.last_mut().unwrap();
            *last = last.checked_mul(width).ok_or_else(invalid)?;
            let len = shape
                .iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d as usize))
                .ok_or_else(invalid)?;
            if len as u64 > (size - 32).saturating_sub(input.stream_position()?) {
                return Err(invalid());
            }
            let mut data = vec![0; len];
            input.read_exact(&mut data)?;
            let array = view(&Array::from_slice(&data, &shape), dtype)?;
            array.eval()?;
            *slot = Some(array);
        }
    }
    if input.stream_position()? != size - 32 {
        return Err(invalid());
    }
    layers.clone_from_slice(&restored);
    Ok(length)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::cache::{DharaCache, GatedDeltaCache, KvCache};

    #[test]
    fn round_trip_all_layer_kinds_and_mixed_dtypes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.mlexkv");
        let control = GenerationControl::default();
        let key = [7; 32];
        let data = Array::from_slice(&[1.0f32, -2., 0.5, 4.], &[1, 1, 2, 2]);
        let mut kv = KvCache::new();
        kv.update_and_fetch(
            ops::astype(&data, Dtype::Float16).unwrap(),
            ops::astype(&data, Dtype::BFloat16).unwrap(),
        )
        .unwrap();
        let recurrent = GatedDeltaCache {
            conv_state: Some(data.clone()),
            recur_state: Some(data.clone()),
        };
        let dhara = DharaCache {
            attn: kv.clone(),
            canon_d: Some(data),
            ..Default::default()
        };
        let original = vec![
            LayerCache::Attention(kv),
            LayerCache::GatedDelta(recurrent),
            LayerCache::Dhara(dhara),
        ];
        save(&path, &key, &[1, 2], &original, control).unwrap();
        let mut layers = vec![
            LayerCache::new_attention(),
            LayerCache::new_gated_delta(),
            LayerCache::new_dhara(),
        ];
        assert_eq!(
            restore(&path, &key, &[1, 2, 3], &mut layers, control).unwrap(),
            2
        );
        for (left, right) in original.iter().zip(layers.iter()) {
            for (a, b) in left.arrays().into_iter().zip(right.arrays()) {
                assert_eq!(a.is_some(), b.is_some());
                if let (Some(a), Some(b)) = (a, b) {
                    assert_eq!(a.shape(), b.shape());
                    assert_eq!(a.dtype(), b.dtype());
                    assert_eq!(a.to_vec_f32().unwrap(), b.to_vec_f32().unwrap());
                }
            }
        }
    }

    #[test]
    fn validate_before_restore_and_preserve_previous_file_on_abort() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.mlexkv");
        let key = [1; 32];
        let ok = GenerationControl::default();
        save(&path, &key, &[1, 2], &[], ok).unwrap();
        let flag = std::sync::atomic::AtomicBool::new(true);
        let stopped = GenerationControl {
            cancelled: Some(&flag),
            ..ok
        };
        assert!(save(&path, &key, &[4], &[], stopped).is_err());
        assert_eq!(restore(&path, &key, &[1, 2, 3], &mut [], ok).unwrap(), 2);
        assert!(restore(&path, &[2; 32], &[1, 2, 3], &mut [], ok).is_err());
        assert!(restore(&path, &key, &[1, 3, 4], &mut [], ok).is_err());
        assert!(restore(&path, &key, &[1, 2], &mut [], ok).is_err());
        let mut data = fs::read(&path).unwrap();
        data[100] ^= 1;
        fs::write(&path, data).unwrap();
        assert!(restore(&path, &key, &[1, 2, 3], &mut [], ok).is_err());
        fs::write(&path, b"truncated").unwrap();
        assert!(restore(&path, &key, &[1, 2, 3], &mut [], ok).is_err());
    }
}
