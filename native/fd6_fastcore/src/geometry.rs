use crate::types::{Bbox, ShapeRecord, Span};

pub fn rasterize_shape(shape: &ShapeRecord, width: usize, height: usize) -> (Vec<Span>, Bbox) {
    let bbox = shape.bbox(width, height);
    if bbox.is_empty() {
        return (Vec::new(), Bbox::empty());
    }

    let spans = match shape {
        ShapeRecord::Circle { x, y, r } => rasterize_circle(*x, *y, *r, bbox, width),
        ShapeRecord::Ellipse { x, y, rx, ry } => rasterize_ellipse(*x, *y, *rx, *ry, bbox, width),
        ShapeRecord::RotatedEllipse {
            x,
            y,
            rx,
            ry,
            angle,
        } => rasterize_bbox(bbox, |px, py| {
            let dx = px as f64 - x;
            let dy = py as f64 - y;
            let rad = angle.to_radians();
            let cos_a = rad.cos();
            let sin_a = rad.sin();
            let xr = cos_a * dx + sin_a * dy;
            let yr = -sin_a * dx + cos_a * dy;
            let rxv = rx.max(1e-6);
            let ryv = ry.max(1e-6);
            (xr / rxv).powi(2) + (yr / ryv).powi(2) <= 1.0
        }),
        ShapeRecord::Rectangle { .. } => rasterize_full_bbox(bbox),
        ShapeRecord::RotatedRectangle {
            x,
            y,
            hw,
            hh,
            angle,
        } => rasterize_bbox(bbox, |px, py| {
            let dx = px as f64 - x;
            let dy = py as f64 - y;
            let rad = angle.to_radians();
            let cos_a = rad.cos();
            let sin_a = rad.sin();
            let xr = cos_a * dx + sin_a * dy;
            let yr = -sin_a * dx + cos_a * dy;
            xr.abs() <= *hw && yr.abs() <= *hh
        }),
        ShapeRecord::Line {
            x,
            y,
            half_len,
            half_thickness,
            angle,
        } => rasterize_bbox(bbox, |px, py| {
            let dx = px as f64 - x;
            let dy = py as f64 - y;
            let rad = angle.to_radians();
            let cos_a = rad.cos();
            let sin_a = rad.sin();
            let xr = cos_a * dx + sin_a * dy;
            let yr = -sin_a * dx + cos_a * dy;
            xr.abs() <= *half_len && yr.abs() <= *half_thickness
        }),
        ShapeRecord::Triangle {
            x1,
            y1,
            x2,
            y2,
            x3,
            y3,
        } => rasterize_bbox(bbox, |px, py| {
            let px = px as f64;
            let py = py as f64;
            let d1 = edge(*x1, *y1, *x2, *y2, px, py);
            let d2 = edge(*x2, *y2, *x3, *y3, px, py);
            let d3 = edge(*x3, *y3, *x1, *y1, px, py);
            let has_neg = d1 < 0.0 || d2 < 0.0 || d3 < 0.0;
            let has_pos = d1 > 0.0 || d2 > 0.0 || d3 > 0.0;
            !(has_neg && has_pos)
        }),
    };

    if spans.is_empty() {
        return (Vec::new(), Bbox::empty());
    }
    (spans, bbox)
}

fn rasterize_circle(x: f64, y: f64, r: f64, bbox: Bbox, width: usize) -> Vec<Span> {
    let radius_sq = r.max(1e-6).powi(2);
    let mut spans = Vec::with_capacity(bbox.y1.saturating_sub(bbox.y0));
    for row in bbox.y0..bbox.y1 {
        let dy = row as f64 - y;
        let remain = radius_sq - dy * dy;
        if remain < 0.0 {
            continue;
        }
        let extent = remain.sqrt();
        if let Some((x1, x2)) = span_bounds(x - extent, x + extent, width) {
            spans.push(Span { y: row, x1, x2 });
        }
    }
    spans
}

fn rasterize_ellipse(x: f64, y: f64, rx: f64, ry: f64, bbox: Bbox, width: usize) -> Vec<Span> {
    let rxv = rx.max(1e-6);
    let ryv = ry.max(1e-6);
    let mut spans = Vec::with_capacity(bbox.y1.saturating_sub(bbox.y0));
    for row in bbox.y0..bbox.y1 {
        let dy = row as f64 - y;
        let inner = 1.0 - (dy * dy) / (ryv * ryv);
        if inner < 0.0 {
            continue;
        }
        let extent = rxv * inner.sqrt();
        if let Some((x1, x2)) = span_bounds(x - extent, x + extent, width) {
            spans.push(Span { y: row, x1, x2 });
        }
    }
    spans
}

fn rasterize_full_bbox(bbox: Bbox) -> Vec<Span> {
    let mut spans = Vec::with_capacity(bbox.y1.saturating_sub(bbox.y0));
    for row in bbox.y0..bbox.y1 {
        spans.push(Span {
            y: row,
            x1: bbox.x0,
            x2: bbox.x1 - 1,
        });
    }
    spans
}

fn rasterize_bbox<F>(bbox: Bbox, mut inside: F) -> Vec<Span>
where
    F: FnMut(usize, usize) -> bool,
{
    let mut spans = Vec::with_capacity(bbox.y1.saturating_sub(bbox.y0));
    for row in bbox.y0..bbox.y1 {
        let mut run_start: Option<usize> = None;
        for col in bbox.x0..bbox.x1 {
            if inside(col, row) {
                if run_start.is_none() {
                    run_start = Some(col);
                }
            } else if let Some(start) = run_start.take() {
                spans.push(Span {
                    y: row,
                    x1: start,
                    x2: col - 1,
                });
            }
        }
        if let Some(start) = run_start.take() {
            spans.push(Span {
                y: row,
                x1: start,
                x2: bbox.x1 - 1,
            });
        }
    }
    spans
}

fn span_bounds(x0: f64, x1: f64, width: usize) -> Option<(usize, usize)> {
    let start = x0.ceil().max(0.0) as usize;
    let end = x1.floor().min(width as f64 - 1.0) as isize;
    if end < start as isize {
        return None;
    }
    Some((start, end as usize))
}

fn edge(ax: f64, ay: f64, bx: f64, by: f64, px: f64, py: f64) -> f64 {
    (bx - ax) * (py - ay) - (by - ay) * (px - ax)
}
