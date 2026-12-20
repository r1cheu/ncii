# Development Rules

## Research scripts

- Assume inputs follow the agreed format. Fix nonstandard data at the source.
- Avoid defensive `raise` statements and fallback logic for hypothetical edge cases. Let library errors surface and add handling when an actual problem occurs.
- Add an upfront check only for a known risk of silently producing incorrect results.
