"""Quarantine dimension mismatches and finish the full dataset leakage audit."""
import json
from pathlib import Path
import time

import yaml

from prepare_dataset import ROOT, REVISION, check_downloaded, write_json


def main():
    records = json.loads((ROOT / 'full_image_manifest.json').read_text())
    failures = json.loads((ROOT / 'full_download_failures.json').read_text())
    if any(not f['error'].startswith('COCO dimensions differ from image dimensions:') for f in failures):
        raise RuntimeError('A download failure needs retry or separate investigation.')
    source = {split: json.loads((ROOT/'source'/f'{split}.json').read_text()) for split in ['train','val','test']}
    expected = {(split, i['file_name']) for split, doc in source.items() for i in doc['images']}
    accepted = {(r['split'],r['file']) for r in records}
    excluded = {(f['split'],f['file']) for f in failures}
    if accepted & excluded or accepted | excluded != expected:
        raise RuntimeError('Accepted and quarantined images do not reconcile with source metadata.')
    exclusions = []
    for failure in failures:
        split, name = failure['split'], failure['file']
        image = next(i for i in source[split]['images'] if i['file_name']==name)
        from PIL import Image
        with Image.open(ROOT/'quarantine'/split/name) as picture:
            actual = list(picture.size)
        exclusions.append({**failure, 'source_dimensions':[image['width'],image['height']],
                           'actual_dimensions':actual,
                           'decision':'Exclude image and its annotations from model experiments; retain the source in quarantine. No bounding-box coordinates were guessed.'})
    write_json(ROOT/'quarantine'/'exclusions.json',exclusions)
    write_json(ROOT/'full_status.json',{'status':'checking_cross_split_duplicates','accepted_images':len(records),'quarantined_images':len(exclusions)})
    print('Starting exact-content and perceptual cross-split checks',flush=True)
    started=time.monotonic()
    source_audit=check_downloaded(records,ROOT/'full_source_image_audit.json',fail_on_exact=False)
    similarity_exclusions={}
    for pair in source_audit['near_duplicate_candidates']:
        key=(pair['left_split'],pair['left'])
        similarity_exclusions.setdefault(key,[]).append(pair)
    priority={'train':0,'val':1,'test':2}
    for group in source_audit['exact_cross_split_duplicates']:
        highest=max(priority[split] for split,_ in group)
        for split,name in group:
            if priority[split]<highest:
                similarity_exclusions.setdefault((split,name),[])
    for (split,name),pairs in similarity_exclusions.items():
        if split=='test':
            raise RuntimeError('Cleaning must preserve the held-out test set.')
        exclusions.append({'split':split,'file':name,
                           'reason':'Conservative cross-split similarity exclusion',
                           'related_pairs':pairs,
                           'decision':'Keep raw data but omit this image from experiment lists. Perceptual similarity alone does not prove duplicate content.'})
    records=[r for r in records if (r['split'],r['file']) not in similarity_exclusions]
    accepted={(r['split'],r['file']) for r in records}
    write_json(ROOT/'quarantine'/'exclusions.json',exclusions)
    write_json(ROOT/'full_clean_image_manifest.json',records)
    audit=check_downloaded(records,ROOT/'full_image_audit.json')
    summary={'revision':REVISION,'accepted_images':len(records),'quarantined_images':len(exclusions),
             'dimension_mismatches':len(failures),
             'source_exact_duplicate_groups':len(source_audit['exact_cross_split_duplicates']),
             'source_similarity_pairs':len(source_audit['near_duplicate_candidates']),
             'similarity_excluded_images':len(similarity_exclusions),
             'exact_duplicate_groups':len(audit['exact_cross_split_duplicates']),
             'near_duplicate_candidates':len(audit['near_duplicate_candidates']),
             'audit_seconds':round(time.monotonic()-started,2),'splits':{},
             'test_set_used_for_model_evaluation':False}
    names=[c['name'] for c in sorted(source['train']['categories'],key=lambda c:c['id'])]
    config={'path':str(ROOT/'dataset'),'names':names}
    for split, document in source.items():
        image_ids={i['id'] for i in document['images'] if (split,i['file_name']) in accepted}
        boxes=[a for a in document['annotations'] if a['image_id'] in image_ids]
        summary['splits'][split]={'images':len(image_ids),'boxes':len(boxes),'classes':len({a['category_id'] for a in boxes})}
        listing=ROOT/'dataset'/f'full_{split}.txt'
        listing.write_text(''.join(str(ROOT/'dataset'/'images'/split/r['file'])+'\n' for r in records if r['split']==split))
        config[split]=str(listing)
    if audit['near_duplicate_candidates']:
        summary['status']='near_duplicate_review_required'
    else:
        (ROOT/'dataset'/'full.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
        summary['status']='ready_for_experiments'
    write_json(ROOT/'full_status.json',summary)
    print(json.dumps(summary,indent=2),flush=True)
    output=Path('/path/to/Project/results/data')
    output.mkdir(parents=True,exist_ok=True)
    for file,name in [(ROOT/'full_status.json','preparation_status.json'),(ROOT/'quarantine'/'exclusions.json','quarantined_images.json'),(ROOT/'full_source_image_audit.json','source_leakage_audit.json'),(ROOT/'full_image_audit.json','clean_leakage_audit.json')]:
        (output/name).write_bytes(file.read_bytes())


if __name__=='__main__':
    main()
