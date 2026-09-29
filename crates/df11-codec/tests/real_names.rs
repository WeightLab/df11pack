//! Definitions against real checkpoints -- names, shapes and dtypes; no weights.
//!
//! Every other test proves a definition is *reproduced*; stand-in models carry the
//! definition's own module names, so they cannot show the definition fits a real
//! model. These fixtures are the safetensors headers of real source checkpoints
//! and of the real DF11 releases made from them (`phase0/fetch_real_headers.py`;
//! no weights). Discovery runs on the real source names, and what it would write
//! is compared with what the release contains:
//!
//! - the same units;
//! - each unit's weight count equal to the release's `sign_mantissa` length, and
//!   its tensor count to `split_positions` + 1 -- the concatenation membership;
//! - every compressed tensor BF16;
//! - every tensor copied unchanged with the release's dtype and shape (a release made
//!   from a checkpoint cast to BF16 cannot be reproduced; those are listed in KNOWN);
//! - every other tensor in the same place: a directory release's unit shards hold
//!   exactly our siblings, its remainder exactly our passthrough; a single-file
//!   release holds exactly what we would write.

use df11_codec::arch::ArchDef;
use df11_codec::discover::discover;
use df11_codec::keys::map_names;
use df11_codec::write::{remainder_name, shard_name};
use df11_fixtures::architecture_defs;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

const DF11: [&str; 6] = [
    "luts",
    "encoded_exponent",
    "sign_mantissa",
    "output_positions",
    "gaps",
    "split_positions",
];

/// name -> (dtype, shape), over every file of one side.
fn tensors(side: &Value) -> BTreeMap<String, (String, Vec<u64>)> {
    let mut out = BTreeMap::new();
    for (_, h) in side["files"].as_object().unwrap() {
        for (n, v) in h["tensors"].as_object().unwrap() {
            let shape = v[1]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap())
                .collect();
            out.insert(n.clone(), (v[0].as_str().unwrap().to_string(), shape));
        }
    }
    out
}

fn numel(shape: &[u64]) -> u64 {
    shape.iter().product()
}

/// Everything wrong with one definition against its real checkpoint.
fn check(name: &str, fx: &Value, def: &ArchDef) -> Vec<String> {
    let mut bad = Vec::new();
    let src = tensors(&fx["source"]);
    let rel = tensors(&fx["release"]);

    // What we would see: the writer's own name map -- the ComfyUI prefix, the
    // definition's key rules, and a tied lm_head.
    let tied = fx["source"]["tie_word_embeddings"]
        .as_bool()
        .unwrap_or(false);
    let physical: Vec<String> = src.keys().cloned().collect();
    let map = match map_names(def, &physical, tied) {
        Ok(m) => m,
        Err(e) => return vec![format!("name mapping failed: {e}")],
    };
    let names = map.visible();
    let lookup = |n: &str| src[map.physical(n).expect("visible")].clone();

    let found = match discover(def, &names) {
        Ok(f) => f,
        Err(e) => return vec![format!("discovery failed: {e}")],
    };

    let ours: BTreeSet<&str> = found.units.iter().map(|u| u.name.as_str()).collect();
    let theirs: BTreeSet<&str> = rel
        .keys()
        .filter_map(|n| n.strip_suffix(".encoded_exponent"))
        .collect();
    if ours != theirs {
        let only_ours: Vec<_> = ours.difference(&theirs).take(5).collect();
        let only_theirs: Vec<_> = theirs.difference(&ours).take(5).collect();
        bad.push(format!(
            "units differ: {} ours, {} release; only ours {only_ours:?}, only release {only_theirs:?}",
            ours.len(),
            theirs.len()
        ));
    }

    let mut not_bf16: BTreeMap<String, usize> = BTreeMap::new();
    for u in &found.units {
        if !theirs.contains(u.name.as_str()) {
            continue;
        }
        let n: u64 = u.tensors.iter().map(|t| numel(&lookup(t).1)).sum();
        let want = rel[&format!("{}.sign_mantissa", u.name)].1[0];
        if n != want {
            bad.push(format!("{}: {n} weights, release {want}", u.name));
        }
        let splits = rel[&format!("{}.split_positions", u.name)]
            .1
            .first()
            .copied()
            .unwrap_or(0);
        if u.tensors.len() as u64 != splits + 1 {
            bad.push(format!(
                "{}: {} tensors, release split_positions implies {}",
                u.name,
                u.tensors.len(),
                splits + 1
            ));
        }
        for t in &u.tensors {
            let d = lookup(t).0;
            if d != "BF16" {
                *not_bf16.entry(d).or_insert(0) += 1;
            }
        }
    }
    if !not_bf16.is_empty() {
        bad.push(format!("source not BF16: {not_bf16:?} tensors to compress"));
    }

    // Tensors copied unchanged must have the release's dtype and shape: df11pack never
    // converts them, so a release made from a cast checkpoint cannot be reproduced.
    let mut copied_dtype: BTreeMap<String, usize> = BTreeMap::new();
    let copied = found
        .passthrough
        .iter()
        .chain(found.units.iter().flat_map(|u| u.siblings.iter()));
    for t in copied {
        if let Some((rd, rs)) = rel.get(t) {
            let (sd, ss) = lookup(t);
            if sd != *rd {
                *copied_dtype.entry(format!("{sd}->{rd}")).or_insert(0) += 1;
            }
            if ss != *rs {
                bad.push(format!("{t}: shape {ss:?}, release {rs:?}"));
            }
        }
    }
    if !copied_dtype.is_empty() {
        bad.push(format!("copied tensor dtype differs: {copied_dtype:?}"));
    }

    // Placement of everything that is not compressed.
    let df11_of = |u: &str| -> Vec<String> { DF11.iter().map(|f| format!("{u}.{f}")).collect() };
    if def.layout.single_file() {
        let mut want: BTreeSet<String> = found.passthrough.iter().cloned().collect();
        for u in &found.units {
            want.extend(u.siblings.iter().cloned());
            want.extend(df11_of(&u.name));
        }
        let got: BTreeSet<String> = rel.keys().cloned().collect();
        diff(&mut bad, "single file", &want, &got);
    } else {
        let files = fx["release"]["files"].as_object().unwrap();
        let in_file = |f: &str| -> BTreeSet<String> {
            files
                .get(f)
                .map(|h| h["tensors"].as_object().unwrap().keys().cloned().collect())
                .unwrap_or_default()
        };
        for u in &found.units {
            let mut want: BTreeSet<String> = u.siblings.iter().cloned().collect();
            want.extend(df11_of(&u.name));
            diff(
                &mut bad,
                &shard_name(&u.name),
                &want,
                &in_file(&shard_name(&u.name)),
            );
        }
        let want: BTreeSet<String> = found.passthrough.iter().cloned().collect();
        let rem = remainder_name(def.layout);
        diff(&mut bad, rem, &want, &in_file(rem));
    }
    let _ = name;
    bad
}

fn diff(bad: &mut Vec<String>, what: &str, want: &BTreeSet<String>, got: &BTreeSet<String>) {
    if want != got {
        let missing: Vec<_> = want.difference(got).take(4).collect();
        let extra: Vec<_> = got.difference(want).take(4).collect();
        bad.push(format!(
            "{what}: {} tensors expected, release has {}; we have and it lacks {missing:?}; it has and we lack {extra:?}",
            want.len(),
            got.len()
        ));
    }
}

/// Divergences that are understood, each with every failure line it produces, exactly
/// (counts and dtypes included). The test fails on anything else -- a new or changed
/// line included -- and on a listed divergence that no longer occurs, so this list
/// cannot go stale. See FINDINGS, "Definitions against real checkpoints".
const KNOWN: [(&str, &[&str], &str); 7] = [
    // The release was made from the source cast to BF16; df11pack refuses non-BF16
    // tensors to compress and copies the others unchanged. phase0/cast_bf16.py casts a
    // checkpoint first (shown to reproduce Krea-2 and Qwen3.5; inferred for the rest).
    (
        "hidream-i1-diffusers",
        &[
            r#"source not BF16: {"F16": 1072} tensors to compress"#,
            r#"copied tensor dtype differs: {"F16->BF16": 543}"#,
        ],
        "F16 source",
    ),
    (
        "krea2-comfyui",
        &[
            r#"source not BF16: {"F32": 5} tensors to compress"#,
            r#"copied tensor dtype differs: {"F32->BF16": 169}"#,
        ],
        "174 F32 tensors (5 in units), all BF16 in the release",
    ),
    (
        "omnigen2-transformer-diffusers",
        &[
            r#"source not BF16: {"F32": 302} tensors to compress"#,
            r#"copied tensor dtype differs: {"F32->BF16": 280}"#,
        ],
        "F32 source",
    ),
    (
        "wan-diffusers",
        &[
            r#"source not BF16: {"F32": 400} tensors to compress"#,
            r#"copied tensor dtype differs: {"F32->BF16": 570}"#,
        ],
        "F32 source",
    ),
    // Its tied lm_head is now reproduced; only the dtype remains.
    (
        "omnigen2-mllm",
        &[
            r#"source not BF16: {"F32": 416} tensors to compress"#,
            r#"copied tensor dtype differs: {"F32->BF16": 409}"#,
        ],
        "F32 source",
    ),
    (
        "qwen3.5-mingyi",
        &[r#"copied tensor dtype differs: {"F32->BF16": 48}"#],
        "48 F32 tensors outside units, BF16 in the release",
    ),
    // `__x0__` is an empty marker tensor (shape [0]): BF16 in the source, F32 in the
    // release. Its header differs, so the file hash cannot match; values of the other
    // tensors were not compared (headers only).
    (
        "chroma-radiance-comfyui",
        &[r#"copied tensor dtype differs: {"BF16->F32": 1}"#],
        "empty __x0__ marker is F32 in the release",
    ),
];

#[test]
fn definitions_fit_real_checkpoints() {
    // The headers are committed, so their absence is a broken checkout, not a
    // reason to skip.
    let root = df11_fixtures::workspace_root().expect("repository root");
    let dir = root.join("phase0/fixtures/real_headers");
    let entries = std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let defs: BTreeMap<String, ArchDef> = architecture_defs()
        .into_iter()
        .map(|(n, t)| (n, ArchDef::from_toml(&t).unwrap()))
        .collect();
    let mut report = Vec::new();
    let mut failed = 0;
    let mut paths: Vec<_> = entries.map(|e| e.expect("read_dir entry").path()).collect();
    paths.sort();
    assert!(
        paths.len() >= 32,
        "{} real headers in {}; 32 are committed",
        paths.len(),
        dir.display()
    );
    for p in paths {
        let fx: Value = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
        let name = fx["definition"].as_str().unwrap().to_string();
        let bad = check(&name, &fx, &defs[&name]);
        let known = KNOWN.iter().find(|(n, _, _)| *n == name);
        match (bad.is_empty(), known) {
            (true, None) => report.push(format!("  ok     {name}")),
            (true, Some(_)) => {
                failed += 1;
                report.push(format!(
                    "  FIXED? {name}: listed in KNOWN but now fits; remove it"
                ));
            }
            (false, Some((_, marks, why)))
                if bad.iter().all(|b| marks.iter().any(|m| b == m))
                    && marks.iter().all(|m| bad.iter().any(|b| b == m)) =>
            {
                report.push(format!("  known  {name}: {why}"));
            }
            (false, _) => {
                failed += 1;
                report.push(format!("  FAIL   {name}"));
                report.extend(bad.iter().take(6).map(|b| format!("          {b}")));
            }
        }
    }
    eprintln!("{}", report.join("\n"));
    assert_eq!(failed, 0, "\n{}", report.join("\n"));
}
