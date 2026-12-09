# Restoring complete analysis records

The reporting notebook embeds 139 compact study input files. Some optional GPU workflows check the complete archived files, including columns omitted from the statistical projection. The accompanying `full_record_fields.zip` restores 68 full records needed for that use. It contains case-level fields and protocol material. All radiographs and fitted parameter files are obtained separately.

From the repository root, extract to a new directory:

```bash
python scripts/extract_study_records.py runs/study --full-manifest
```

Omit `--full-manifest` for the compact statistical input set. The restored 139 files constitute the inputs distributed here. The original, wider study inventory also described artifacts outside that subset. For definitions, grouping and model-specific inputs, see [the workflow guide](../docs/workflows.md).
