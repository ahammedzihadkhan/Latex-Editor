use eframe::egui::ColorImage;
use hayro::hayro_interpret::font::{Glyph, GlyphRun};
use hayro::hayro_interpret::hayro_cmap::BfString;
use hayro::hayro_interpret::{
    interpret_page, BlendMode, ClipPath, Context, Device, DrawMode, DrawProps, Image, ImageDrawProps,
    InterpreterCache, InterpreterSettings, SoftMask, TransformExt,
};
use hayro::hayro_syntax::Pdf;
use hayro::kurbo::{BezPath, Point, Rect, Shape};
use hayro::vello_cpu::color::palette::css::WHITE;
use hayro::{render, PixmapSettings, RenderCache, RenderSettings};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct PdfChar {
    pub text: String,
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

pub struct RenderedPage {
    pub image: ColorImage,
    pub pt_width: f32,
    pub pt_height: f32,
    pub chars: Vec<PdfChar>,
}

struct PdfTextExtractor {
    chars: Vec<PdfChar>,
}

impl<'a> Device<'a> for PdfTextExtractor {
    fn draw_path(&mut self, _: &BezPath, _: DrawProps<'a>, _: &DrawMode) {}
    fn push_clip_path(&mut self, _: &ClipPath) {}
    fn push_transparency_group(&mut self, _: f32, _: Option<SoftMask<'a>>, _: BlendMode) {}
    fn draw_image(&mut self, _: Image<'a, '_>, _: ImageDrawProps<'a>) {}
    fn pop_clip(&mut self) {}
    fn pop_transparency_group(&mut self) {}

    fn draw_glyph_run(&mut self, glyph_run: &GlyphRun<'_, 'a>, props: DrawProps<'a>, _: &DrawMode) {
        for g in glyph_run.glyphs() {
            let text = match g.as_unicode() {
                Some(BfString::Char(c)) if !c.is_control() => c.to_string(),
                Some(BfString::String(s)) if !s.is_empty() && !s.chars().all(char::is_control) => s,
                _ => continue,
            };
            let m = props.transform * g.transform();
            let p0 = m * Point::new(0.0, 0.0);
            let (x0, y0, x1, y1) = match &**g {
                Glyph::Outline(og) => {
                    let ptop = m * Point::new(0.0, 1000.0);
                    let fh = ((ptop.x - p0.x).hypot(ptop.y - p0.y) as f32).clamp(4.0, 144.0);
                    let bb = og.outline().bounding_box();
                    let y_base = p0.y as f32;
                    if bb.width() > 0.0 || bb.height() > 0.0 {
                        let r = m.transform_rect_bbox(bb);
                        let gx0 = (r.x0 as f32).min(p0.x as f32);
                        let gx1 = (r.x1 as f32).max(gx0 + fh * 0.25);
                        let gy0 = (r.y0 as f32).min(y_base - fh * 0.78).max(0.0);
                        let gy1 = (r.y1 as f32).max(y_base + fh * 0.22);
                        (gx0, gy0, gx1, gy1)
                    } else {
                        let p1 = m * Point::new(350.0, 0.0);
                        let gx0 = p0.x.min(p1.x) as f32;
                        let gx1 = (p0.x.max(p1.x) as f32).max(gx0 + fh * 0.25);
                        (gx0, (y_base - fh * 0.78).max(0.0), gx1, y_base + fh * 0.22)
                    }
                }
                Glyph::Type3(t3) => {
                    let ptop = m * Point::new(0.0, 1.0);
                    let mut fh = (ptop.x - p0.x).hypot(ptop.y - p0.y) as f32;
                    let scale_unit = if fh < 2.0 {
                        fh *= 1000.0;
                        1000.0
                    } else {
                        1.0
                    };
                    fh = fh.clamp(4.0, 144.0);
                    let adv = t3.advance_width().unwrap_or(0.5) as f64;
                    let p1 = m * Point::new(if adv > 5.0 { adv } else { adv * scale_unit }, 0.0);
                    let gx0 = p0.x.min(p1.x) as f32;
                    let gx1 = (p0.x.max(p1.x) as f32).max(gx0 + fh * 0.25);
                    let y_base = p0.y as f32;
                    (gx0, (y_base - fh * 0.78).max(0.0), gx1, y_base + fh * 0.22)
                }
            };
            self.chars.push(PdfChar { text, x0, y0, x1, y1 });
        }
    }
}

fn sort_reading_order(mut chars: Vec<PdfChar>) -> Vec<PdfChar> {
    if chars.is_empty() {
        return chars;
    }
    chars.sort_by(|a, b| a.y0.total_cmp(&b.y0).then_with(|| a.x0.total_cmp(&b.x0)));
    let mut line_start = 0;
    while line_start < chars.len() {
        let mut line_mid = (chars[line_start].y0 + chars[line_start].y1) * 0.5;
        let mut line_h = (chars[line_start].y1 - chars[line_start].y0).max(6.0);
        let mut line_end = line_start + 1;
        while line_end < chars.len() {
            let mid = (chars[line_end].y0 + chars[line_end].y1) * 0.5;
            if (mid - line_mid).abs() <= line_h * 0.55 {
                let h = (chars[line_end].y1 - chars[line_end].y0).max(6.0);
                line_h = line_h.max(h);
                line_mid = (line_mid + mid) * 0.5;
                line_end += 1;
            } else {
                break;
            }
        }
        chars[line_start..line_end].sort_by(|a, b| a.x0.total_cmp(&b.x0));
        line_start = line_end;
    }
    chars
}

fn render_one_page<'a>(
    page: &'a hayro::hayro_syntax::page::Page<'a>,
    cache: &RenderCache<'a>,
    interp_cache: &InterpreterCache<'a>,
    interpreter_settings: &InterpreterSettings,
    render_settings: &RenderSettings,
    pixmap_settings: &PixmapSettings,
    extract_text: bool,
) -> RenderedPage {
    let (pt_w, pt_h) = page.render_dimensions();
    let pixmap = render(page, cache, interpreter_settings, render_settings, pixmap_settings);
    let image = ColorImage::from_rgba_premultiplied(
        [pixmap.width() as usize, pixmap.height() as usize],
        pixmap.data_as_u8_slice(),
    );
    let chars = if extract_text {
        let mut state = Context::new(
            page.initial_transform(true).to_kurbo(),
            Rect::new(0.0, 0.0, pt_w as f64, pt_h as f64),
            interp_cache,
            page.xref(),
            interpreter_settings.clone(),
        );
        let mut extractor = PdfTextExtractor { chars: Vec::new() };
        interpret_page(page, &mut state, &mut extractor);
        sort_reading_order(extractor.chars)
    } else {
        Vec::new()
    };
    RenderedPage {
        image,
        pt_width: pt_w,
        pt_height: pt_h,
        chars,
    }
}

/// Render up to `max_pages` pages of a PDF file into egui ColorImages using pure-Rust hayro.
pub fn render_pdf_file(path: &Path, scale: f32, max_pages: usize) -> Result<Vec<RenderedPage>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("Failed to read PDF: {e}"))?;
    let pdf = Pdf::new(bytes).map_err(|e| format!("Failed to parse PDF: {e:?}"))?;

    let pages = pdf.pages();
    let count = pages.len().min(max_pages);
    if count == 0 {
        return Ok(Vec::new());
    }

    let interpreter_settings = InterpreterSettings::default();
    let render_settings = RenderSettings::default();
    let pixmap_settings = PixmapSettings {
        x_scale: scale,
        y_scale: scale,
        bg_color: WHITE,
    };
    let extract_text = max_pages > 1 || scale >= 0.8;

    if count == 1 {
        let cache = RenderCache::new();
        let interp_cache = InterpreterCache::new();
        return Ok(vec![render_one_page(
            &pages[0],
            &cache,
            &interp_cache,
            &interpreter_settings,
            &render_settings,
            &pixmap_settings,
            extract_text,
        )]);
    }

    let workers = std::thread::available_parallelism().map_or(2, |n| n.get()).min(4).min(count);
    let chunk_size = count.div_ceil(workers);
    let mut out = Vec::with_capacity(count);
    std::thread::scope(|s| {
        let handles: Vec<_> = pages[..count]
            .chunks(chunk_size)
            .map(|chunk| {
                let interp_set = &interpreter_settings;
                let ren_set = &render_settings;
                let pix_set = &pixmap_settings;
                s.spawn(move || {
                    let cache = RenderCache::new();
                    let interp_cache = InterpreterCache::new();
                    chunk
                        .iter()
                        .map(|p| render_one_page(p, &cache, &interp_cache, interp_set, ren_set, pix_set, extract_text))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        for h in handles {
            if let Ok(mut part) = h.join() {
                out.append(&mut part);
            }
        }
    });
    Ok(out)
}
