"""Import and run the existing personal Baballonia face model and calibration."""
from __future__ import annotations
import json,math,shutil
from pathlib import Path
import cv2,numpy as np
from .common import ROOT,config_hash,json_write
from .control_filters import OneEuro

FACE_NAMES=['cheekPuffLeft','cheekPuffRight','cheekSuckLeft','cheekSuckRight','jawOpen','jawForward','jawLeft','jawRight',
 'noseSneerLeft','noseSneerRight','mouthFunnel','mouthPucker','mouthLeft','mouthRight','mouthRollUpper','mouthRollLower',
 'mouthShrugUpper','mouthShrugLower','mouthClose','mouthSmileLeft','mouthSmileRight','mouthFrownLeft','mouthFrownRight',
 'mouthDimpleLeft','mouthDimpleRight','mouthUpperUpLeft','mouthUpperUpRight','mouthLowerDownLeft','mouthLowerDownRight',
 'mouthPressLeft','mouthPressRight','mouthStretchLeft','mouthStretchRight','tongueOut','tongueUp','tongueDown','tongueLeft',
 'tongueRight','tongueRoll','tongueBendDown','tongueCurlUp','tongueSquish','tongueFlat','tongueTwistLeft','tongueTwistRight']


def import_profile(source,destination,*,use_stock=False):
    source,destination=Path(source),Path(destination)
    settings=source/'Data/Settings/ApplicationData/LocalSettings.json'
    saved=json.loads(settings.read_text(encoding='utf-8-sig'))
    if not use_stock and not saved.get('AppSettings_PersonalFaceModelEnabled'):
        raise ValueError('Source does not have its personal face model enabled')
    model=source/'faceModel.onnx' if use_stock else source/'Data/ProjectBabble/Models/personal_face_model.onnx'
    if not model.is_file():raise FileNotFoundError(model)
    if destination.exists():raise FileExistsError('Profile destination exists; choose a new import directory')
    destination.mkdir(parents=True)
    shutil.copy2(model,destination/model.name);shutil.copy2(settings,destination/'source-settings.json')
    vrcft=source/'Data/VRCFaceTracking/LocalSettings.json'
    if vrcft.exists():
        shutil.copy2(vrcft,destination/'vrcft-settings.json')
        (destination/'VRCFaceTracking').mkdir()
        shutil.copy2(vrcft,destination/'VRCFaceTracking/LocalSettings.json')
    enabled=saved.get('AppSettings_FaceOneEuroEnabled',saved.get('AppSettings_OneEuroEnabled',True))
    cutoff=saved.get('AppSettings_FaceOneEuroMinFreqCutoff',saved.get('AppSettings_OneEuroMinFreqCutoff',.5))
    beta=saved.get('AppSettings_FaceOneEuroSpeedCutoff',saved.get('AppSettings_OneEuroSpeedCutoff',3.))
    profile={'version':1,'model':model.name,'model_sha256':config_hash(model),
        'camera_address':saved.get('LastOpenedFaceCamera',''),'preferred_backend':saved.get('LastOpenedPreferredCaptureFaceCamera',''),
        'camera_transform':saved['FaceCamera'],'filter':{'enabled':enabled,'min_cutoff':cutoff,'beta':beta,'derivative_cutoff':1.},
        'calibration':{name:saved.get('CalibrationParams',{}).get('/'+name,{'Lower':0,'Upper':1,'Min':0,'Max':1}) for name in FACE_NAMES},
        'output':{'address':saved.get('OSCAddress','127.0.0.1'),'port':saved.get('OSCOutPort',8888),
                  'prefix':saved.get('AppSettings_OSCPrefix',''),'integrated_bridge':saved.get('VRC_BuiltInBridgeEnabled',False)},
        'source_installation':str(source),'source_settings_sha256':config_hash(settings),
        'startup':'Stopped until Start is pressed; source autostart flags preserved only in source-settings.json.'}
    validate_profile(profile);json_write(destination/'profile.json',profile)
    return profile


def validate_profile(profile):
    if profile.get('version')!=1 or set(profile.get('calibration',{}))!=set(FACE_NAMES):raise ValueError('Invalid face profile')
    for name,c in profile['calibration'].items():
        if not all(isinstance(c[k],(int,float)) and math.isfinite(c[k]) for k in ['Lower','Upper','Min','Max']):raise ValueError('Invalid face calibration: '+name)
        if c['Upper']<=c['Lower'] or not 0<=c['Min']<c['Max']<=1:raise ValueError('Invalid face range: '+name)
    f=profile['filter']
    if not math.isfinite(f['min_cutoff']) or f['min_cutoff']<=0 or not math.isfinite(f['beta']) or f['beta']<0:raise ValueError('Invalid face filter')
    t=profile['camera_transform']
    if not math.isfinite(t['Gamma']) or t['Gamma']<=0 or not math.isfinite(t['RotationRadians']):raise ValueError('Invalid face camera transform')
    if any(not isinstance(t['Roi'][k],int) or t['Roi'][k]<0 for k in ['X','Y','Width','Height']):raise ValueError('Invalid face camera crop')
    return profile


def camera_gray(image,settings):
    if image is None or image.dtype!=np.uint8:raise ValueError('Expected a decoded uint8 camera frame')
    result=image
    if result.ndim==3:result=result[:,:,0] if settings.get('UseRedChannel') else cv2.cvtColor(result,cv2.COLOR_BGR2GRAY)
    # Baballonia's Gamma property is actually a linear brightness multiplier.
    gain=float(np.float32(settings.get('Gamma',1.)))
    if gain!=1.:result=np.clip(np.rint(result.astype(np.float64)*gain),0,255).astype(np.uint8)
    return result


def transform(image,settings,size=(224,224)):
    """Crop in sensor pixels, then orient and resize for the mouth model."""
    if image is None or image.dtype!=np.uint8:raise ValueError('Expected a decoded uint8 camera frame')
    h,w=image.shape[:2];r=settings['Roi'];x,y,rw,rh=[int(r[k]) for k in ['X','Y','Width','Height']]
    if x<0 or y<0 or rw<=0 or rh<=0 or x+rw>w or y+rh>h:x,y,rw,rh=0,0,w,h
    result=camera_gray(image[y:y+rh,x:x+rw],settings)
    angle=float(np.float32(settings.get('RotationRadians',0.)));hf=settings.get('UseHorizontalFlip',False);vf=settings.get('UseVerticalFlip',False)
    tw,th=size
    if angle or hf or vf:
        co,si=math.cos(angle),math.sin(angle);scale=1/(abs(co)+abs(si));hs=(-1 if hf else 1)*scale;vs=(-1 if vf else 1)*scale
        matrix=np.array([[tw/rw*co*hs,th/rh*si*hs,(tw-(tw*co+th*si)*hs)*.5],
                         [-tw/rw*si*vs,th/rh*co*vs,(th+(tw*si-th*co)*vs)*.5]],np.float64)
        return cv2.warpAffine(result,matrix,size)
    return cv2.resize(result,size,interpolation=cv2.INTER_LINEAR)


class FaceRunner:
    def __init__(self,folder,profile=None):
        import onnxruntime as ort
        self.folder=Path(folder)
        if profile is None:
            profile = json.loads((self.folder/'profile.json').read_text())
        self.profile = validate_profile(profile)
        model=self.folder/self.profile['model']
        if config_hash(model)!=self.profile['model_sha256']:raise ValueError('Imported face model checksum changed')
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session=ort.InferenceSession(str(model),sess_options=options,providers=['CPUExecutionProvider'])
        inputs=self.session.get_inputs();outputs=self.session.get_outputs()
        if len(inputs)!=1 or inputs[0].shape!=[1,1,224,224] or len(outputs)!=1 or outputs[0].shape!=[1,45]:raise ValueError('Expected Baballonia 1x1x224x224 -> 45 face model')
        names=self.session.get_modelmeta().custom_metadata_map.get('blendshape_names')
        self.names=[x.lstrip('/') for x in json.loads(names)] if names else FACE_NAMES
        if self.names!=FACE_NAMES:raise ValueError('Face model uses a different output order')
        self.input_name=inputs[0].name;self.filters={name:OneEuro() for name in self.names}

    def update(self,image,timestamp,already_transformed=False):
        gray=image if already_transformed else transform(image,self.profile['camera_transform'])
        if gray.shape!=(224,224) or gray.dtype!=np.uint8:raise ValueError('Expected a transformed 224x224 grayscale frame')
        tensor=np.ascontiguousarray(gray[None,None],np.float32)*np.float32(1/255)
        values=self.session.run(None,{self.input_name:tensor})[0][0]
        if not np.isfinite(values).all():raise ValueError('Face model produced nonfinite values')
        raw=dict(zip(self.names,map(float,values)));filtered={};output={};f=self.profile['filter']
        for name,value in raw.items():
            v=self.filters[name].update(value,timestamp,f['min_cutoff'],f['beta'],f['derivative_cutoff']) if f['enabled'] else value
            filtered[name]=v;c=self.profile['calibration'][name]
            output[name]=float(np.clip(c['Min']+(v-c['Lower'])/(c['Upper']-c['Lower'])*(c['Max']-c['Min']),c['Min'],c['Max']))
        return {'timestamp':timestamp,'raw':raw,'filtered':filtered,'output':output,'preview':gray}
