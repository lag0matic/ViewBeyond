"""Map-style lazy dataset, usable directly with PyTorch DataLoader."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .common import ROOT,config_hash
from .inspect import json_lines


def eye_images(image,size):
    if image is None or image.ndim!=2 or image.shape[1]!=2*image.shape[0]:
        raise ValueError("Expected decoded side-by-side grayscale eyes")
    half=image.shape[0]
    return np.stack([cv2.resize(image[:,:half],(size,size),interpolation=cv2.INTER_AREA),
                     cv2.resize(image[:,half:],(size,size),interpolation=cv2.INTER_AREA)]).astype(np.float32)/255.


def augment_eyes(images,rng,config):
    # Same affine perturbation on both eyes; no flips or eye swaps.
    size=images.shape[-1]
    angle=rng.uniform(-config["rotation_degrees"],config["rotation_degrees"])
    scale=1+rng.uniform(-config["scale_fraction"],config["scale_fraction"])
    matrix=cv2.getRotationMatrix2D(((size-1)/2,(size-1)/2),angle,scale)
    matrix[:,2]+=rng.uniform(-config["translate_fraction"],config["translate_fraction"],2)*size
    contrast=1+rng.uniform(-config["contrast_fraction"],config["contrast_fraction"])
    brightness=rng.uniform(-config["brightness_fraction"],config["brightness_fraction"])
    result=[]
    for image in images:
        transformed=cv2.warpAffine(image,matrix,(size,size),flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REFLECT_101)
        transformed=transformed*contrast+brightness
        transformed+=rng.normal(0,config["noise_std"],transformed.shape).astype(np.float32)
        result.append(np.clip(transformed,0,1))
    return np.asarray(result,dtype=np.float32)


class EyeSessionDataset:
    def __init__(self,folder,split="train",label_mode="reviewed",augment=False,
                 allow_proposals=False,require_labels=True,verify_sources=True):
        self.folder=Path(folder);self.meta=json.loads((self.folder/"manifest.json").read_text())
        if label_mode not in ("reviewed","proposal"):raise ValueError("Unknown label mode")
        if label_mode=="proposal" and not allow_proposals:
            raise ValueError("Weak proposal labels require explicit allow_proposals=True")
        if augment and split!="train":raise ValueError("Validation/test augmentation is forbidden")
        if verify_sources:
            for path,digest in self.meta["source_hashes"].items():
                if config_hash(ROOT/path)!=digest:raise ValueError("Prepared dataset source changed: "+path)
        self.split,self.mode,self.augment=split,label_mode,augment
        self.verify_images=bool(verify_sources and self.meta.get("schema_version",1)>=2)
        self.config=self.meta["config"];self.epoch=0
        self.rows=[]
        for row in json_lines(self.folder/"samples.jsonl"):
            if row["split"]!=split:continue
            mask=row["proposal_mask"] if label_mode=="proposal" else (row["evaluation_mask"] if split!="train" else row["reviewed_mask"])
            if require_labels and not any(mask):continue
            self.rows.append(row)

    def __len__(self):return len(self.rows)

    def set_epoch(self,epoch):self.epoch=int(epoch)

    def __getitem__(self,index):
        row=self.rows[index]
        image_path=(ROOT/row["image"]).resolve()
        session_root=(ROOT/"data/sessions"/row["session_id"]).resolve()
        if not image_path.is_relative_to(session_root):raise ValueError("Image path escaped session")
        image_bytes=image_path.read_bytes()
        if self.verify_images and hashlib.sha256(image_bytes).hexdigest()!=row.get("image_sha256"):
            raise ValueError("Prepared source image changed: "+str(image_path))
        decoded=cv2.imdecode(np.frombuffer(image_bytes,dtype=np.uint8),cv2.IMREAD_GRAYSCALE)
        images=eye_images(decoded,self.config["image_size"])
        if self.augment:
            digest=hashlib.sha256(f'{self.config["seed"]}:{self.epoch}:{row["sample_id"]}'.encode()).digest()
            rng=np.random.default_rng(int.from_bytes(digest[:8],"little"))
            images=augment_eyes(images,rng,self.config["augmentation"])
        if self.mode=="proposal":
            labels,mask,weights=row["proposal_labels"],row["proposal_mask"],row["proposal_weights"]
        else:
            labels,weights=row["reviewed_labels"],row["reviewed_weights"]
            mask=row["reviewed_mask"] if self.split=="train" else row["evaluation_mask"]
        mask=np.asarray(mask,dtype=np.bool_)
        labels=np.asarray([0. if v is None else v for v in labels],dtype=np.float32)
        weights=np.asarray(weights,dtype=np.float32)*mask
        return {"images":images[:,None,:,:],"labels":labels,"mask":mask,"weights":weights,
                "sample_id":row["sample_id"],"session_id":row["session_id"],"frame_id":row["frame_id"]}

