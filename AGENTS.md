# Development Rules

## Research scripts

- Assume inputs follow the agreed format. Fix nonstandard data at the source.
- Avoid defensive `raise` statements and fallback logic for hypothetical edge cases. Let library errors surface and add handling when an actual problem occurs.
- Add an upfront check only for a known risk of silently producing incorrect results.

## Publication figures

Use Nature’s [figure specifications](https://research-figure-guide.nature.com/figures/preparing-figures-our-specifications/) and [layout and export guide](https://research-figure-guide.nature.com/figures/building-and-exporting-figure-panels/) as the default for manuscript figures.

- Design at final print size. Use 89 mm for one column or 183 mm for two columns. Keep the height at or below 170 mm.
- Use Arial or Helvetica at 5–7 pt. Label panels in reading order with bold, upright, lowercase letters at 8 pt.
- Use black text and a colour-blind-friendly palette. Use symbols or line styles to distinguish groups that would be hard to tell apart by colour alone.
- Label axes with units. Avoid background grids and decorative effects. Check labels, legends and data marks for overlap or clipping at print size.
- Export an editable vector PDF with embedded fonts. For Matplotlib, set `pdf.fonttype = 42` and, when exporting SVG, `svg.fonttype = "none"`.
