"""Fit a constant-box majority-class detector on training labels and score validation."""
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from ultralytics.utils.metrics import ap_per_class

from prepare_dataset import ROOT, write_json


def accepted(split):
    return {Path(line).name for line in (ROOT/'dataset'/f'full_{split}.txt').read_text().splitlines()}


def main():
    status=json.loads((ROOT/'full_status.json').read_text())
    if status['status']!='ready_for_experiments':
        raise RuntimeError('Dataset checks are not complete.')
    train=json.loads((ROOT/'source'/'train.json').read_text())
    val=json.loads((ROOT/'source'/'val.json').read_text())
    train_names=accepted('train')
    images={i['id']:i for i in train['images'] if i['file_name'] in train_names}
    train_boxes=[a for a in train['annotations'] if a['image_id'] in images]
    counts=Counter(a['category_id'] for a in train_boxes)
    majority=min(counts,key=lambda c:(-counts[c],c))
    boxes=[]
    for box in train_boxes:
        if box['category_id']!=majority: continue
        image=images[box['image_id']]
        x,y,w,h=box['bbox']
        boxes.append([x/image['width'],y/image['height'],(x+w)/image['width'],(y+h)/image['height']])
    predicted=np.median(boxes,axis=0)
    labels=defaultdict(list)
    for box in val['annotations']:
        labels[box['image_id']].append(box)
    threshold=np.linspace(.5,.95,10)
    correct=[]
    targets=[]
    val_names=accepted('val')
    for image in sorted(val['images'],key=lambda i:i['file_name']):
        if image['file_name'] not in val_names: continue
        overlap=[]
        for box in labels[image['id']]:
            targets.append(box['category_id'])
            if box['category_id']!=majority: continue
            x,y,w,h=box['bbox']
            ground=np.array([x/image['width'],y/image['height'],(x+w)/image['width'],(y+h)/image['height']])
            intersection=np.maximum(0,np.minimum(predicted[2:],ground[2:])-np.maximum(predicted[:2],ground[:2])).prod()
            union=(predicted[2:]-predicted[:2]).prod()+(ground[2:]-ground[:2]).prod()-intersection
            overlap.append(intersection/max(union,1e-12))
        correct.append(max(overlap,default=0)>=threshold)
    result=ap_per_class(np.asarray(correct),np.ones(len(correct)),np.full(len(correct),majority),np.asarray(targets),plot=False)
    ap=result[5]
    name=next(c['name'] for c in train['categories'] if c['id']==majority)
    report={
        'model':'Constant normalized bounding box with the majority training aircraft class',
        'majority_class_id':majority,'majority_class':name,'predicted_xyxy_normalized':predicted.tolist(),
        'training_images':len(images),'validation_images':len(correct),'validation_objects':len(targets),
        'metrics':{'precision_macro':float(result[2].mean()),'recall_macro':float(result[3].mean()),
                   'mAP50':float(ap[:,0].mean()),'mAP50_95':float(ap.mean())},
        'test_set_used':False,
        'limitations':'One fixed box and one class per image. Equal confidence scores produce a deterministic tied-score ordering. This is a simple lower-bound reference, not a deployable detector.',
    }
    output=Path('/path/to/Project/results/baseline')
    write_json(output/'validation.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__': main()
