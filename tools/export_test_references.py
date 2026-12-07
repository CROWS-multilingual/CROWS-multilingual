"""Export database-backed reference fixtures for an existing user audio directory.

Run with: python tools/export_test_references.py tests/<user_id>
Uses psql connection environment variables; defaults to the local analysis database.
Null text values are recorded in expected.json and written as empty text files.
"""
import argparse
import json
import os
import shutil
from pathlib import Path
import subprocess
from uuid import UUID

TEXT_FIELDS = {
    'reference_prompt': 'content',
    'reference_english_prompt': 'content_retranslate_en',
    'hypothesis_transcript_in_target_language': 'spoken_native',
    'hypothesis_transcript_in_english': 'spoken_english',
}
SCORE_FIELDS = {
    'wer': 'wer_std_v3', 'cer': 'cer_std_v3',
    'semantic_score': 'semantic_score_std_v3',
    'anchor_similarity': 'anchor_similarity',
    'v1_weighted_df_confidence': 'v1_weighted_df_confidence',
    'v1_1_logistic_df_confidence': 'v1_1_logistic_df_confidence',
    'v1_2_svm_df_confidence': 'v1_2_svm_df_confidence',
    'duration': 'duration',
}


def verdict(row):
    """Apply the requested strict thresholds, preserving the repeated weighted term."""
    def above(key, threshold):
        return row[key] is not None and row[key] > threshold
    return 'yes' if (above('v1_2_svm_df_confidence', .5683)
                     or above('v1_weighted_df_confidence', .5262)
                     or above('v1_weighted_df_confidence', .5828)) else 'no'


def recording_directories(root):
    UUID(root.name)
    directories = []
    for language in sorted(root.iterdir()):
        if not language.is_dir() or language.name == 'seed':
            continue
        for directory in sorted(language.iterdir()):
            if directory.is_dir():
                UUID(directory.name)
                directories.append(directory)
    if not directories:
        raise ValueError(f'No recording directories in {root}')
    if len({d.name for d in directories}) != len(directories):
        raise ValueError('Duplicate file IDs across language directories')
    return directories


def fetch(root, directories):
    # IDs are validated UUIDs before interpolation; no arbitrary path text enters SQL.
    user_id = str(UUID(root.name))
    ids = ','.join("('%s')" % str(UUID(d.name)) for d in directories)
    sql = f"""
BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY;
SELECT json_build_object(
 'files', (SELECT json_agg(row_to_json(r)) FROM (
  SELECT requested.id, s.id AS script_found, e.file_id AS embedding_found,
   s.content, s.content_retranslate_en, f.spoken_native, f.spoken_english,
   f.wer_std_v3, f.cer_std_v3, f.semantic_score_std_v3,
   f.v1_weighted_df_confidence, f.v1_1_logistic_df_confidence,
   f.v1_2_svm_df_confidence, f.duration, e.anchor_similarity
  FROM (VALUES {ids}) requested(id)
  LEFT JOIN public.files f ON f.id = requested.id
  LEFT JOIN public.scripts s ON s.id = f.script_id
  LEFT JOIN public.speechbrain_spkrec_ecapa_voxceleb_embeddings_v2 e ON e.file_id = f.id
 ) r),
 'seeds', (SELECT json_agg(embedding::text) FROM
 public.seed_voice_speechbrain_spkrec_ecapa_voxceleb_embeddings
 WHERE user_id = '{user_id}')
);
ROLLBACK;
"""
    env = os.environ.copy()
    for key, value in {'PGHOST': 'localhost', 'PGUSER': 'postgres',
                       'PGDATABASE': 'postprocess_analysis', 'PGPASSWORD': 'postgres'}.items():
        env.setdefault(key, value)
    result = subprocess.run(['psql', '-X', '-q', '-t', '-A', '-v', 'ON_ERROR_STOP=1'],
                            input=sql, text=True, capture_output=True, check=True, env=env)
    return json.loads(result.stdout)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def export(root, clean_missing=False):
    directories = recording_directories(root)
    data = fetch(root, directories)
    rows = data['files'] or []
    by_id = {row['id']: row for row in rows}
    if len(rows) != len(directories) or set(by_id) != {d.name for d in directories}:
        raise ValueError('Missing or duplicate database file/embedding rows')
    if not clean_missing and any(row['script_found'] is None for row in rows):
        raise ValueError('Missing script row')
    if len(data['seeds'] or []) != 1:
        raise ValueError('Expected exactly one seed embedding')
    seed = json.loads(data['seeds'][0])
    if not isinstance(seed, list) or len(seed) != 192 or any(v is None for v in seed):
        raise ValueError('Missing or invalid seed embedding')
    removed = []
    # Validate everything before writing any fixtures.
    payloads = []
    for directory in directories:
        row = by_id[directory.name]
        expected = {key: row[source] for key, source in (TEXT_FIELDS | SCORE_FIELDS).items()}
        expected['predicted_synthetic_risk_verdict'] = verdict(row)
        expected['speaker_embedding_row_found'] = row['embedding_found'] is not None
        json.dumps(expected, allow_nan=False)
        if clean_missing and (row['script_found'] is None
                              or not expected['speaker_embedding_row_found']
                              or any(value is None or (isinstance(value, str) and not value.strip())
                                     for value in expected.values())):
            removed.append(directory)
            continue
        payloads.append((directory, expected))
    if clean_missing:
        write_json(root / 'metadata_cleanup_report.json', {
            'user_id': root.name, 'retained': len(payloads), 'removed': len(removed),
            'removed_recordings': [str(d.relative_to(root)) for d in removed],
        })
        for directory in removed:
            shutil.rmtree(directory)
    write_json(root / 'seed_embedding.json', seed)
    for directory, expected in payloads:
        for key in TEXT_FIELDS:
            (directory / f'{key}.txt').write_text(expected[key] or '', encoding='utf-8')
        for key in SCORE_FIELDS:
            write_json(directory / f'{key}.json', expected[key])
        (directory / 'predicted_synthetic_risk_verdict.txt').write_text(
            expected['predicted_synthetic_risk_verdict'], encoding='utf-8')
        write_json(directory / 'expected.json', expected)
    return len(payloads)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('user_directory', type=Path)
    parser.add_argument('--clean-missing', action='store_true',
                        help='Remove recording folders with missing requested database values')
    args = parser.parse_args()
    print(f'Exported references for {export(args.user_directory.resolve(), clean_missing=args.clean_missing)} recordings')
