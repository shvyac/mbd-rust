use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

pub struct Series {
    pub name: &'static str,
    pub color: &'static str,
    pub dash: Option<&'static str>,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
}

pub fn write_text(path: &str, text: &str) {
    if let Some(parent) = Path::new(path).parent() {
        fs::create_dir_all(parent).expect("create output directory");
    }
    fs::write(path, text).unwrap_or_else(|err| panic!("write {path}: {err}"));
}

pub fn write_csv(path: &str, header: &str, rows: &[Vec<f64>]) {
    if let Some(parent) = Path::new(path).parent() {
        fs::create_dir_all(parent).expect("create output directory");
    }
    let file = File::create(path).unwrap_or_else(|err| panic!("create {path}: {err}"));
    let mut out = BufWriter::new(file);
    writeln!(out, "{header}").expect("write csv header");
    for row in rows {
        for (i, value) in row.iter().enumerate() {
            if i > 0 {
                write!(out, ",").expect("write csv separator");
            }
            write!(out, "{value:.10e}").expect("write csv value");
        }
        writeln!(out).expect("write csv row");
    }
}

pub fn write_svg(path: &str, title: &str, x_label: &str, y_label: &str, series: &[Series]) {
    if let Some(parent) = Path::new(path).parent() {
        fs::create_dir_all(parent).expect("create output directory");
    }
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for curve in series {
        for (&x, &y) in curve.x.iter().zip(curve.y.iter()) {
            xmin = xmin.min(x);
            xmax = xmax.max(x);
            ymin = ymin.min(y);
            ymax = ymax.max(y);
        }
    }
    if !xmin.is_finite() {
        return;
    }
    if (xmax - xmin).abs() < 1e-15 {
        xmax = xmin + 1.0;
    }
    if (ymax - ymin).abs() < 1e-15 {
        ymax = ymin + 1.0;
        ymin -= 1.0;
    }
    let pad = 0.05 * (ymax - ymin);
    ymin -= pad;
    ymax += pad;

    let width = 960.0;
    let height = 540.0;
    let left = 78.0;
    let right = 168.0;
    let top = 42.0;
    let bottom = 52.0;
    let x_of = |x: f64| left + (x - xmin) / (xmax - xmin) * (width - left - right);
    let y_of = |y: f64| top + (ymax - y) / (ymax - ymin) * (height - top - bottom);

    let mut svg = String::new();
    svg.push_str(&format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"960\" height=\"540\" viewBox=\"0 0 960 540\">\n\
         <rect width=\"960\" height=\"540\" fill=\"#ffffff\"/>\n\
         <text x=\"480\" y=\"24\" text-anchor=\"middle\" font-family=\"DejaVu Sans, sans-serif\" font-size=\"16\">{title}</text>\n",
        title = escape(title)
    ));

    let ticks = 5;
    for k in 0..=ticks {
        let frac = k as f64 / ticks as f64;
        let x = xmin + frac * (xmax - xmin);
        let y = ymin + frac * (ymax - ymin);
        let px = x_of(x);
        let py = y_of(y);
        svg.push_str(&format!(
            "<line x1=\"{px:.2}\" y1=\"{top:.2}\" x2=\"{px:.2}\" y2=\"{bottom_y:.2}\" stroke=\"#e6e6e6\"/>\n\
             <line x1=\"{left:.2}\" y1=\"{py:.2}\" x2=\"{right_x:.2}\" y2=\"{py:.2}\" stroke=\"#e6e6e6\"/>\n\
             <text x=\"{px:.2}\" y=\"{label_y:.2}\" text-anchor=\"middle\" font-family=\"DejaVu Sans, sans-serif\" font-size=\"11\" fill=\"#333\">{xtick}</text>\n\
             <text x=\"{ylabel_x:.2}\" y=\"{py:.2}\" text-anchor=\"end\" font-family=\"DejaVu Sans, sans-serif\" font-size=\"11\" fill=\"#333\">{ytick}</text>\n",
            bottom_y = height - bottom,
            right_x = width - right,
            label_y = height - bottom + 16.0,
            ylabel_x = left - 8.0,
            xtick = escape(&format_tick(x)),
            ytick = escape(&format_tick(y)),
        ));
    }
    let axis_bottom = height - bottom;
    let axis_right = width - right;
    svg.push_str(&format!(
        "<rect x=\"{left:.2}\" y=\"{top:.2}\" width=\"{w:.2}\" height=\"{h:.2}\" fill=\"none\" stroke=\"#222\"/>\n\
         <text x=\"{xlabel_x:.2}\" y=\"{xlabel_y:.2}\" text-anchor=\"middle\" font-family=\"DejaVu Sans, sans-serif\" font-size=\"13\">{x_label}</text>\n\
         <text x=\"18\" y=\"{ylabel_y:.2}\" text-anchor=\"middle\" font-family=\"DejaVu Sans, sans-serif\" font-size=\"13\" transform=\"rotate(-90 18 {ylabel_y:.2})\">{y_label}</text>\n",
        w = axis_right - left,
        h = axis_bottom - top,
        xlabel_x = 0.5 * (left + axis_right),
        xlabel_y = height - 12.0,
        ylabel_y = 0.5 * (top + axis_bottom),
        x_label = escape(x_label),
        y_label = escape(y_label),
    ));

    for curve in series {
        let mut points = String::new();
        for (&x, &y) in curve.x.iter().zip(curve.y.iter()) {
            points.push_str(&format!("{:.2},{:.2} ", x_of(x), y_of(y)));
        }
        let dash = curve
            .dash
            .map(|pattern| format!(" stroke-dasharray=\"{pattern}\""))
            .unwrap_or_default();
        svg.push_str(&format!(
            "<polyline fill=\"none\" stroke=\"{color}\" stroke-width=\"1.8\"{dash} points=\"{points}\"/>\n",
            color = curve.color
        ));
    }

    for (i, curve) in series.iter().enumerate() {
        let y = 56.0 + i as f64 * 18.0;
        let x = width - right + 16.0;
        svg.push_str(&format!(
            "<line x1=\"{x:.2}\" y1=\"{y:.2}\" x2=\"{x2:.2}\" y2=\"{y:.2}\" stroke=\"{color}\" stroke-width=\"2\"/>\n\
             <text x=\"{text_x:.2}\" y=\"{text_y:.2}\" font-family=\"DejaVu Sans, sans-serif\" font-size=\"12\" fill=\"#222\">{name}</text>\n",
            x2 = x + 22.0,
            text_x = x + 28.0,
            text_y = y + 4.0,
            color = curve.color,
            name = escape(curve.name),
        ));
    }
    svg.push_str("</svg>\n");
    fs::write(path, svg).unwrap_or_else(|err| panic!("write {path}: {err}"));
}

pub fn wrap_to_pi(angle: f64) -> f64 {
    let mut wrapped = angle.rem_euclid(std::f64::consts::TAU);
    if wrapped > std::f64::consts::PI {
        wrapped -= std::f64::consts::TAU;
    }
    wrapped
}

pub fn unwrap_angle(previous: f64, wrapped: f64) -> f64 {
    previous + wrap_to_pi(wrapped - wrap_to_pi(previous))
}

fn format_tick(value: f64) -> String {
    if value == 0.0 {
        "0".to_string()
    } else if value.abs() >= 1000.0 || value.abs() < 0.01 {
        format!("{value:.2e}")
    } else {
        format!("{value:.4}")
    }
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}
