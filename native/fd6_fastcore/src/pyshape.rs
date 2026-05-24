use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::types::{ShapeKind, ShapeRecord};

impl ShapeRecord {
    pub fn from_pydict(shape: &Bound<'_, PyDict>) -> PyResult<Self> {
        let type_name = shape
            .get_item("type")?
            .ok_or_else(|| PyValueError::new_err("shape dict is missing 'type'"))?
            .extract::<String>()?;
        match ShapeKind::from_name(type_name.as_str()) {
            Some(ShapeKind::Circle) => Ok(Self::Circle {
                x: extract_f64(shape, "x")?,
                y: extract_f64(shape, "y")?,
                r: extract_f64(shape, "r")?,
            }),
            Some(ShapeKind::Ellipse) => Ok(Self::Ellipse {
                x: extract_f64(shape, "x")?,
                y: extract_f64(shape, "y")?,
                rx: extract_f64(shape, "rx")?,
                ry: extract_f64(shape, "ry")?,
            }),
            Some(ShapeKind::RotatedEllipse) => Ok(Self::RotatedEllipse {
                x: extract_f64(shape, "x")?,
                y: extract_f64(shape, "y")?,
                rx: extract_f64(shape, "rx")?,
                ry: extract_f64(shape, "ry")?,
                angle: extract_f64(shape, "angle")?,
            }),
            Some(ShapeKind::Rectangle) => Ok(Self::Rectangle {
                x: extract_f64(shape, "x")?,
                y: extract_f64(shape, "y")?,
                hw: extract_f64(shape, "hw")?,
                hh: extract_f64(shape, "hh")?,
            }),
            Some(ShapeKind::RotatedRectangle) => Ok(Self::RotatedRectangle {
                x: extract_f64(shape, "x")?,
                y: extract_f64(shape, "y")?,
                hw: extract_f64(shape, "hw")?,
                hh: extract_f64(shape, "hh")?,
                angle: extract_f64(shape, "angle")?,
            }),
            Some(ShapeKind::Triangle) => Ok(Self::Triangle {
                x1: extract_f64(shape, "x1")?,
                y1: extract_f64(shape, "y1")?,
                x2: extract_f64(shape, "x2")?,
                y2: extract_f64(shape, "y2")?,
                x3: extract_f64(shape, "x3")?,
                y3: extract_f64(shape, "y3")?,
            }),
            Some(ShapeKind::Line) => Ok(Self::Line {
                x: extract_f64(shape, "x")?,
                y: extract_f64(shape, "y")?,
                half_len: extract_f64(shape, "half_len")?,
                half_thickness: extract_f64(shape, "half_thickness")?,
                angle: extract_f64(shape, "angle")?,
            }),
            Some(ShapeKind::GradientSquare) => Ok(Self::GradientSquare {
                x: extract_f64(shape, "x")?,
                y: extract_f64(shape, "y")?,
                hw: extract_f64(shape, "hw")?,
                hh: extract_f64(shape, "hh")?,
                angle: extract_f64(shape, "angle")?,
            }),
            Some(ShapeKind::GradientTriangle) => Ok(Self::GradientTriangle {
                x: extract_f64(shape, "x")?,
                y: extract_f64(shape, "y")?,
                hw: extract_f64(shape, "hw")?,
                hh: extract_f64(shape, "hh")?,
                angle: extract_f64(shape, "angle")?,
            }),
            None => Err(PyValueError::new_err(format!(
                "unsupported shape type: {type_name}"
            ))),
        }
    }

    pub fn color_from_pydict(shape: &Bound<'_, PyDict>) -> PyResult<[u8; 4]> {
        let color = shape
            .get_item("color")?
            .ok_or_else(|| PyValueError::new_err("shape dict is missing 'color'"))?
            .extract::<Vec<u8>>()?;
        if color.len() != 4 {
            return Err(PyValueError::new_err("shape color must have 4 channels"));
        }
        Ok([color[0], color[1], color[2], color[3]])
    }

    pub fn to_pydict(
        &self,
        py: Python<'_>,
        color: [u8; 4],
        improvement: Option<f64>,
        rms: Option<f64>,
        shape_count: Option<usize>,
        pixel_count: Option<usize>,
    ) -> PyResult<PyObject> {
        let dict = PyDict::new_bound(py);
        dict.set_item("type", self.output_type_name())?;
        match self {
            Self::Circle { x, y, r } => {
                dict.set_item("x", round3(*x))?;
                dict.set_item("y", round3(*y))?;
                dict.set_item("r", round3(*r))?;
            }
            Self::Ellipse { x, y, rx, ry } => {
                dict.set_item("x", round3(*x))?;
                dict.set_item("y", round3(*y))?;
                dict.set_item("rx", round3(*rx))?;
                dict.set_item("ry", round3(*ry))?;
            }
            Self::RotatedEllipse {
                x,
                y,
                rx,
                ry,
                angle,
            } => {
                dict.set_item("x", round3(*x))?;
                dict.set_item("y", round3(*y))?;
                dict.set_item("rx", round3(*rx))?;
                dict.set_item("ry", round3(*ry))?;
                dict.set_item("angle", round3(*angle))?;
            }
            Self::Rectangle { x, y, hw, hh } => {
                dict.set_item("x", round3(*x))?;
                dict.set_item("y", round3(*y))?;
                dict.set_item("hw", round3(*hw))?;
                dict.set_item("hh", round3(*hh))?;
            }
            Self::RotatedRectangle {
                x,
                y,
                hw,
                hh,
                angle,
            } => {
                dict.set_item("x", round3(*x))?;
                dict.set_item("y", round3(*y))?;
                dict.set_item("hw", round3(*hw))?;
                dict.set_item("hh", round3(*hh))?;
                dict.set_item("angle", round3(*angle))?;
            }
            Self::Triangle {
                x1,
                y1,
                x2,
                y2,
                x3,
                y3,
            } => {
                dict.set_item("x1", round3(*x1))?;
                dict.set_item("y1", round3(*y1))?;
                dict.set_item("x2", round3(*x2))?;
                dict.set_item("y2", round3(*y2))?;
                dict.set_item("x3", round3(*x3))?;
                dict.set_item("y3", round3(*y3))?;
            }
            Self::Line {
                x,
                y,
                half_len,
                half_thickness,
                angle,
            } => {
                dict.set_item("x", round3(*x))?;
                dict.set_item("y", round3(*y))?;
                dict.set_item("hw", round3(*half_len))?;
                dict.set_item("hh", round3(*half_thickness))?;
                dict.set_item("angle", round3(*angle))?;
            }
            Self::GradientSquare {
                x,
                y,
                hw,
                hh,
                angle,
            }
            | Self::GradientTriangle {
                x,
                y,
                hw,
                hh,
                angle,
            } => {
                dict.set_item("x", round3(*x))?;
                dict.set_item("y", round3(*y))?;
                dict.set_item("hw", round3(*hw))?;
                dict.set_item("hh", round3(*hh))?;
                dict.set_item("angle", round3(*angle))?;
            }
        }
        dict.set_item("color", color.to_vec())?;
        if let Some(value) = improvement {
            dict.set_item("improvement", value)?;
        }
        if let Some(value) = rms {
            dict.set_item("rms", value)?;
        }
        if let Some(value) = shape_count {
            dict.set_item("shape_count", value)?;
        }
        if let Some(value) = pixel_count {
            dict.set_item("pixel_count", value)?;
        }
        Ok(dict.into_py(py))
    }

    fn output_type_name(&self) -> &'static str {
        match self {
            Self::Line { .. } => ShapeKind::RotatedRectangle.as_name(),
            _ => self.kind().as_name(),
        }
    }
}

fn extract_f64(shape: &Bound<'_, PyDict>, key: &str) -> PyResult<f64> {
    shape
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("shape dict is missing '{key}'")))?
        .extract::<f64>()
}

fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}
