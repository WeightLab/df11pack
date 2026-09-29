//! `df11pack._df11pack`: the compressor called from Python. The Python package
//! (`df11pack/__init__.py`) builds the definition and calls [`compress`].

use df11_codec::arch::ArchDef;
use df11_codec::huffman::LutMode;
use df11_codec::io_sched::IoMode;
use df11_codec::source::ModelSource;
use df11_codec::write::{write_directory, WriteOptions};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::path::Path;

mod embedded {
    include!(concat!(env!("OUT_DIR"), "/embedded_defs.rs"));
}

/// `(name, toml)` of every built-in definition.
#[pyfunction]
fn builtin_definitions() -> Vec<(String, String)> {
    embedded::EMBEDDED
        .iter()
        .map(|(n, t)| (n.to_string(), t.to_string()))
        .collect()
}

/// Compress `source` (a .safetensors file or a directory of them) into `out` with a
/// definition given as TOML or JSON text. Same encoder, same defaults as the CLI
/// (compat LUTs, DF11 index). The GIL is released while it runs.
#[pyfunction]
#[pyo3(signature = (source, out, definition, is_json, safe=false, ram_bytes=None, workers=None))]
#[allow(clippy::too_many_arguments)]
fn compress<'py>(
    py: Python<'py>,
    source: String,
    out: String,
    definition: String,
    is_json: bool,
    safe: bool,
    ram_bytes: Option<u64>,
    workers: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let def = if is_json {
        ArchDef::from_json(&definition)
    } else {
        ArchDef::from_toml(&definition)
    }
    .map_err(|e| PyValueError::new_err(format!("definition: {e}")))?;
    let report = py
        .allow_threads(|| {
            let model = ModelSource::open(&source).map_err(|e| format!("{source}: {e}"))?;
            let opts = WriteOptions {
                lut_mode: LutMode::Compat,
                ram_budget: ram_bytes,
                workers,
                io: IoMode::Auto,
                verify: safe,
                hashes: false,
                idx8_block: None,
            };
            write_directory(&model, &def, Path::new(&out), &opts).map_err(|e| e.to_string())
        })
        .map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("units", report.units)?;
    d.set_item("source_bytes", report.source_bytes)?;
    d.set_item("output_bytes", report.output_bytes)?;
    d.set_item("shards", report.shards)?;
    d.set_item("remainder", report.remainder)?;
    d.set_item("config", report.config)?;
    d.set_item("tied_dropped", report.tied_dropped)?;
    d.set_item("limited_units", report.limited_units)?;
    d.set_item("verified", report.verified)?;
    Ok(d)
}

#[pymodule]
fn _df11pack(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(compress, m)?)?;
    m.add_function(wrap_pyfunction!(builtin_definitions, m)?)?;
    Ok(())
}
