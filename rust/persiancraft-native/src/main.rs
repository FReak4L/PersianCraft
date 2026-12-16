use std::env;
use std::ffi::{OsStr, OsString};
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::PathBuf;
use std::process;

const MAX_PLATE_BYTES: u64 = 25 * 1024 * 1024;
const MAX_PLATE_DIM: u32 = 4096;
const MAX_PLATE_PIXELS: u64 = 16_777_216;
const MAX_ZWNJ_BYTES: u64 = 4 * 1024 * 1024;
const MAX_PCM_BYTES: u64 = 64 * 1024 * 1024;

fn round6(value: f64) -> f64 {
    if !value.is_finite() {
        return 0.0;
    }
    let rounded = (value * 1_000_000.0).round_ties_even() / 1_000_000.0;
    if rounded == 0.0 {
        0.0
    } else {
        rounded
    }
}

fn fmt_json_f64(value: f64) -> String {
    let rounded = round6(value);
    let formatted = format!("{rounded:.6}");
    let trimmed = formatted.trim_end_matches('0');
    if trimmed.ends_with('.') {
        format!("{trimmed}0")
    } else {
        trimmed.to_string()
    }
}

fn classify_io_error(kind: io::ErrorKind) -> &'static str {
    if kind == io::ErrorKind::NotFound {
        "file_not_found"
    } else {
        "read_error"
    }
}

fn json_opt_str(value: Option<&str>) -> String {
    match value {
        Some(s) => format!("\"{s}\""),
        None => "null".to_string(),
    }
}

fn print_plate_json(
    ok: bool,
    fmt: Option<&str>,
    width: u32,
    height: u32,
    pixels: u64,
    size_bytes: u64,
    reason: Option<&str>,
) {
    println!(
        "{{\"ok\":{},\"format\":{},\"width\":{},\"height\":{},\"pixels\":{},\"size_bytes\":{},\"reason\":{}}}",
        ok,
        json_opt_str(fmt),
        width,
        height,
        pixels,
        size_bytes,
        json_opt_str(reason)
    );
}

fn parse_png_dims(buf: &[u8]) -> Option<(u32, u32)> {
    if buf.len() < 24 || &buf[12..16] != b"IHDR" {
        return None;
    }
    let width = u32::from_be_bytes([buf[16], buf[17], buf[18], buf[19]]);
    let height = u32::from_be_bytes([buf[20], buf[21], buf[22], buf[23]]);
    Some((width, height))
}

fn parse_jpeg_dims(buf: &[u8]) -> Option<(u32, u32)> {
    let len = buf.len();
    let mut pos = 2usize;
    while pos + 1 < len {
        if buf[pos] != 0xFF {
            return None;
        }
        while pos < len && buf[pos] == 0xFF {
            pos += 1;
        }
        if pos >= len {
            return None;
        }
        let marker = buf[pos];
        pos += 1;
        if marker == 0xD9 || marker == 0xDA {
            return None;
        }
        if marker == 0x01 || (0xD0..=0xD8).contains(&marker) {
            continue;
        }
        if pos + 2 > len {
            return None;
        }
        let seg_len = u16::from_be_bytes([buf[pos], buf[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > len {
            return None;
        }
        let is_sof = matches!(
            marker,
            0xC0 | 0xC1 | 0xC2 | 0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
        );
        if is_sof {
            if seg_len < 7 {
                return None;
            }
            let height = u16::from_be_bytes([buf[pos + 3], buf[pos + 4]]) as u32;
            let width = u16::from_be_bytes([buf[pos + 5], buf[pos + 6]]) as u32;
            return Some((width, height));
        }
        pos += seg_len;
    }
    None
}

fn parse_webp_dims(buf: &[u8]) -> Option<(u32, u32)> {
    if buf.len() < 16 {
        return None;
    }
    let fourcc = &buf[12..16];
    if fourcc == b"VP8 " {
        if buf.len() < 30 || buf[23] != 0x9D || buf[24] != 0x01 || buf[25] != 0x2A {
            return None;
        }
        let width = (u16::from_le_bytes([buf[26], buf[27]]) & 0x3FFF) as u32;
        let height = (u16::from_le_bytes([buf[28], buf[29]]) & 0x3FFF) as u32;
        return Some((width, height));
    }
    if fourcc == b"VP8L" {
        if buf.len() < 25 || buf[20] != 0x2F {
            return None;
        }
        let bits = u32::from_le_bytes([buf[21], buf[22], buf[23], buf[24]]);
        let width = (bits & 0x3FFF) + 1;
        let height = ((bits >> 14) & 0x3FFF) + 1;
        return Some((width, height));
    }
    if fourcc == b"VP8X" {
        if buf.len() < 30 {
            return None;
        }
        let width = 1 + (u32::from(buf[24]) | (u32::from(buf[25]) << 8) | (u32::from(buf[26]) << 16));
        let height =
            1 + (u32::from(buf[27]) | (u32::from(buf[28]) << 8) | (u32::from(buf[29]) << 16));
        return Some((width, height));
    }
    None
}

fn cmd_plate_guard(path_arg: &OsStr) -> i32 {
    let path = PathBuf::from(path_arg);
    let meta = match fs::symlink_metadata(&path) {
        Ok(m) => m,
        Err(err) => {
            print_plate_json(
                false,
                None,
                0,
                0,
                0,
                0,
                Some(classify_io_error(err.kind())),
            );
            return 0;
        }
    };
    if meta.file_type().is_symlink() {
        print_plate_json(false, None, 0, 0, 0, 0, Some("symlink_rejected"));
        return 0;
    }
    if !meta.is_file() {
        print_plate_json(false, None, 0, 0, 0, 0, Some("not_a_regular_file"));
        return 0;
    }
    let meta_size = meta.len();
    if meta_size == 0 {
        print_plate_json(false, None, 0, 0, 0, 0, Some("empty_file"));
        return 0;
    }
    if meta_size > MAX_PLATE_BYTES {
        print_plate_json(false, None, 0, 0, 0, meta_size, Some("file_too_large"));
        return 0;
    }

    let file = match File::open(&path) {
        Ok(f) => f,
        Err(err) => {
            print_plate_json(
                false,
                None,
                0,
                0,
                0,
                0,
                Some(classify_io_error(err.kind())),
            );
            return 0;
        }
    };
    if let Ok(fmeta) = file.metadata() {
        if !fmeta.is_file() {
            print_plate_json(false, None, 0, 0, 0, 0, Some("not_a_regular_file"));
            return 0;
        }
    }
    let mut buf = Vec::new();
    if file.take(MAX_PLATE_BYTES + 1).read_to_end(&mut buf).is_err() {
        print_plate_json(false, None, 0, 0, 0, 0, Some("read_error"));
        return 0;
    }
    let actual_size = buf.len() as u64;
    if actual_size == 0 {
        print_plate_json(false, None, 0, 0, 0, 0, Some("empty_file"));
        return 0;
    }
    if actual_size > MAX_PLATE_BYTES {
        print_plate_json(false, None, 0, 0, 0, actual_size, Some("file_too_large"));
        return 0;
    }

    let (fmt, dims) = if buf.starts_with(b"\x89PNG\r\n\x1a\n") {
        ("png", parse_png_dims(&buf))
    } else if buf.starts_with(&[0xFF, 0xD8, 0xFF]) {
        ("jpeg", parse_jpeg_dims(&buf))
    } else if buf.len() >= 12 && &buf[0..4] == b"RIFF" && &buf[8..12] == b"WEBP" {
        ("webp", parse_webp_dims(&buf))
    } else {
        print_plate_json(false, None, 0, 0, 0, actual_size, Some("unsupported_magic"));
        return 0;
    };

    let (width, height) = match dims {
        Some(pair) => pair,
        None => {
            print_plate_json(
                false,
                Some(fmt),
                0,
                0,
                0,
                actual_size,
                Some("malformed_header"),
            );
            return 0;
        }
    };

    let pixels = u64::from(width) * u64::from(height);
    if width == 0
        || height == 0
        || width > MAX_PLATE_DIM
        || height > MAX_PLATE_DIM
        || pixels > MAX_PLATE_PIXELS
    {
        print_plate_json(
            false,
            Some(fmt),
            width,
            height,
            pixels,
            actual_size,
            Some("dimensions_exceed_limit"),
        );
        return 0;
    }

    print_plate_json(true, Some(fmt), width, height, pixels, actual_size, None);
    0
}

fn audit_zwnj_str(text: &str) -> (usize, usize, usize, usize, bool) {
    let mut char_count: usize = 0;
    let mut zwnj_count: usize = 0;
    let mut broken_zwnj_runs: usize = 0;
    let mut spoofing_chars: usize = 0;
    let mut zwnj_run: usize = 0;

    for ch in text.chars() {
        char_count += 1;
        if ch == '\u{200C}' {
            zwnj_count += 1;
            zwnj_run += 1;
            if zwnj_run == 2 {
                broken_zwnj_runs += 1;
            }
        } else {
            zwnj_run = 0;
        }

        let cp = ch as u32;
        if cp == 0x0085
            || cp == 0x2028
            || cp == 0x2029
            || (0x202A..=0x202E).contains(&cp)
            || (0x2066..=0x2069).contains(&cp)
        {
            spoofing_chars += 1;
        }
    }

    let ok = broken_zwnj_runs == 0 && spoofing_chars == 0;
    (char_count, zwnj_count, broken_zwnj_runs, spoofing_chars, ok)
}

fn cmd_zwnj_audit() -> i32 {
    let mut raw = Vec::new();
    if io::stdin()
        .take(MAX_ZWNJ_BYTES + 1)
        .read_to_end(&mut raw)
        .is_err()
    {
        println!("{{\"ok\":false,\"error\":\"read_error\"}}");
        return 1;
    }
    if (raw.len() as u64) > MAX_ZWNJ_BYTES {
        println!("{{\"ok\":false,\"error\":\"input_too_large\"}}");
        return 1;
    }
    let text = match String::from_utf8(raw) {
        Ok(s) => s,
        Err(_) => {
            println!("{{\"ok\":false,\"error\":\"invalid_utf8\"}}");
            return 2;
        }
    };

    let (char_count, zwnj_count, broken_zwnj_runs, spoofing_chars, ok) = audit_zwnj_str(&text);
    println!(
        "{{\"char_count\":{},\"zwnj_count\":{},\"broken_zwnj_runs\":{},\"spoofing_chars\":{},\"ok\":{}}}",
        char_count, zwnj_count, broken_zwnj_runs, spoofing_chars, ok
    );
    0
}

fn cmd_rms_envelope(sample_rate_str: &str, window_ms_str: &str) -> i32 {
    let sample_rate: u32 = match sample_rate_str.parse() {
        Ok(v) if (1..=384_000).contains(&v) => v,
        _ => {
            eprintln!("Invalid sample_rate: {sample_rate_str}");
            return 2;
        }
    };
    let window_ms: u32 = match window_ms_str.parse() {
        Ok(v) if (1..=60_000).contains(&v) => v,
        _ => {
            eprintln!("Invalid window_ms: {window_ms_str}");
            return 2;
        }
    };

    let mut raw = Vec::new();
    if io::stdin()
        .take(MAX_PCM_BYTES + 1)
        .read_to_end(&mut raw)
        .is_err()
    {
        println!("{{\"ok\":false,\"error\":\"read_error\"}}");
        return 1;
    }
    if (raw.len() as u64) > MAX_PCM_BYTES {
        println!("{{\"ok\":false,\"error\":\"pcm_too_large\"}}");
        return 1;
    }

    let total_samples = raw.len() / 2;
    let win_samples = ((u64::from(sample_rate) * u64::from(window_ms)) / 1000).max(1) as usize;
    let mut rms_values: Vec<f64> = Vec::new();

    let mut idx = 0usize;
    while idx < total_samples {
        let end = (idx + win_samples).min(total_samples);
        let count = end - idx;
        let mut sum_sq = 0.0f64;
        for s_idx in idx..end {
            let b_off = s_idx * 2;
            let sample = i16::from_le_bytes([raw[b_off], raw[b_off + 1]]);
            let norm = f64::from(sample) / 32768.0;
            sum_sq += norm * norm;
        }
        let rms = (sum_sq / (count as f64)).sqrt().clamp(0.0, 1.0);
        rms_values.push(rms);
        idx = end;
    }

    if rms_values.is_empty() {
        println!(
            "{{\"mean_rms\":0.0,\"peak_rms\":0.0,\"silence_ratio\":1.0,\"energy_peaks_ms\":[],\"window_ms\":{},\"window_count\":0,\"window_rms\":[]}}",
            window_ms
        );
        return 0;
    }

    let n = rms_values.len() as f64;
    let mut sum_rms = 0.0f64;
    let mut peak_rms = 0.0f64;
    let mut silent_windows: usize = 0;
    for &r in &rms_values {
        sum_rms += r;
        if r > peak_rms {
            peak_rms = r;
        }
        if r < 0.015 {
            silent_windows += 1;
        }
    }
    let mean_rms = sum_rms / n;
    let silence_ratio = (silent_windows as f64) / n;
    let threshold = f64::max(0.08, mean_rms * 1.45);

    let mut peaks_ms: Vec<u64> = Vec::new();
    let mut last_peak_ms: Option<u64> = None;
    for (i, &val) in rms_values.iter().enumerate() {
        if val <= threshold {
            continue;
        }
        let left_ok = i == 0 || val >= rms_values[i - 1];
        let right_ok = i + 1 == rms_values.len() || val >= rms_values[i + 1];
        if left_ok && right_ok {
            let t_ms = (i as u64) * u64::from(window_ms);
            if last_peak_ms.is_none_or(|prev| t_ms >= prev + 400) {
                peaks_ms.push(t_ms);
                last_peak_ms = Some(t_ms);
            }
        }
    }

    let peaks_json: Vec<String> = peaks_ms.iter().map(u64::to_string).collect();
    let win_json: Vec<String> = rms_values.iter().map(|&v| fmt_json_f64(v)).collect();

    println!(
        "{{\"mean_rms\":{},\"peak_rms\":{},\"silence_ratio\":{},\"energy_peaks_ms\":[{}],\"window_ms\":{},\"window_count\":{},\"window_rms\":[{}]}}",
        fmt_json_f64(mean_rms),
        fmt_json_f64(peak_rms),
        fmt_json_f64(silence_ratio),
        peaks_json.join(","),
        window_ms,
        rms_values.len(),
        win_json.join(",")
    );
    0
}

fn main() {
    let args: Vec<OsString> = env::args_os().collect();
    let subcmd = args.get(1).map(|s| s.to_string_lossy());
    let code = match subcmd.as_deref() {
        Some("plate-guard") if args.len() == 3 => cmd_plate_guard(&args[2]),
        Some("zwnj-audit") if args.len() == 2 => cmd_zwnj_audit(),
        Some("rms-envelope") if args.len() == 4 => {
            let sr = args[2].to_string_lossy();
            let win = args[3].to_string_lossy();
            cmd_rms_envelope(&sr, &win)
        }
        _ => {
            eprintln!(
                "Usage: persiancraft-native <plate-guard <path> | zwnj-audit | rms-envelope <sample_rate> <window_ms>>"
            );
            2
        }
    };
    process::exit(code);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fmt_json_f64_always_emits_decimal_float() {
        assert_eq!(fmt_json_f64(0.0), "0.0");
        assert_eq!(fmt_json_f64(-0.0), "0.0");
        assert_eq!(fmt_json_f64(1.0), "1.0");
        assert_eq!(fmt_json_f64(f64::NAN), "0.0");
        assert_eq!(fmt_json_f64(f64::INFINITY), "0.0");
        assert_eq!(fmt_json_f64(0.5), "0.5");
        assert_eq!(fmt_json_f64(0.1234564), "0.123456");
    }

    #[test]
    fn test_classify_io_error_parity() {
        assert_eq!(classify_io_error(io::ErrorKind::NotFound), "file_not_found");
        assert_eq!(
            classify_io_error(io::ErrorKind::PermissionDenied),
            "read_error"
        );
        assert_eq!(classify_io_error(io::ErrorKind::Other), "read_error");
    }

    #[test]
    fn test_audit_zwnj_str_detects_double_zwnj_and_spoofing() {
        let (chars, zwnj, broken, spoof, ok) = audit_zwnj_str("می\u{200C}روم");
        assert_eq!((chars, zwnj, broken, spoof, ok), (6, 1, 0, 0, true));

        let (_, z2, b2, s2, ok2) = audit_zwnj_str("می\u{200C}\u{200C}روم\u{202E}\u{2066}");
        assert_eq!((z2, b2, s2, ok2), (2, 1, 2, false));
    }

    #[cfg(unix)]
    #[test]
    fn test_cmd_plate_guard_accepts_non_utf8_osstr_without_panic() {
        use std::os::unix::ffi::OsStrExt;
        let bad = OsStr::from_bytes(b"/nonexistent_pc_native_\xff\xfe.png");
        assert_eq!(cmd_plate_guard(bad), 0);
    }
}
