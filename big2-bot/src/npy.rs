//! Minimal `.npy` writer.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub trait NpyElem: Copy {
    const DESCR: &'static str;
    fn bytes(v: &[Self]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
    }
}
impl NpyElem for u8 {
    const DESCR: &'static str = "|u1";
}
impl NpyElem for u32 {
    const DESCR: &'static str = "<u4";
}
impl NpyElem for f32 {
    const DESCR: &'static str = "<f4";
}

pub fn write_npy<T: NpyElem>(path: impl AsRef<Path>, data: &[T], shape: &[usize]) -> std::io::Result<()> {
    assert_eq!(shape.iter().product::<usize>(), data.len());
    let shape_str = match shape.len() {
        1 => format!("({},)", shape[0]),
        _ => format!("({})", shape.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(", ")),
    };
    let mut header = format!("{{'descr': '{}', 'fortran_order': False, 'shape': {}, }}", T::DESCR, shape_str);
    let total = 10 + header.len() + 1;
    let pad = (64 - total % 64) % 64;
    header.push_str(&" ".repeat(pad));
    header.push('\n');
    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(b"\x93NUMPY\x01\x00")?;
    f.write_all(&(header.len() as u16).to_le_bytes())?;
    f.write_all(header.as_bytes())?;
    f.write_all(T::bytes(data))?;
    Ok(())
}
