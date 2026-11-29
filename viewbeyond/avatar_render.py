"""A plain schematic mirror for judging the social control outputs."""
import cv2,numpy as np
from .common import project


def draw_face(social,tracking,caption='Preview',status=''):
    canvas=np.full((500,800,3),(35,32,30),np.uint8)
    raise_=social.get('brow_raise') or 0.;lower=social.get('brow_lower') or 0.
    for eye,cx,sign in [('left',220,1),('right',580,-1)]:
        opening=social['eyes'][eye]['opening'];height=max(1,int(65*opening));cy=265
        x0,x1=cx-128,cx+129;y0,y1=cy-height-3,cy+height+4
        roi=canvas[y0:y1,x0:x1];center=(cx-x0,cy-y0)
        mask=np.zeros(roi.shape[:2],np.uint8);cv2.ellipse(mask,center,(125,height),0,0,360,255,-1,cv2.LINE_AA)
        eye_layer=np.full_like(roi,(225,230,232));gaze=social['eyes'][eye];yaw=gaze['yaw_deg'] or 0.;pitch=gaze['pitch_deg'] or 0.
        iris=(round(cx+2.5*yaw)-x0,round(cy-1.8*pitch)-y0);cv2.circle(eye_layer,iris,50,(128,106,60),-1,cv2.LINE_AA)
        cv2.circle(eye_layer,iris,round(14+22*gaze['pupil']),(18,18,18),-1,cv2.LINE_AA)
        cv2.circle(eye_layer,(iris[0]-10,iris[1]-12),6,(245,245,245),-1,cv2.LINE_AA)
        alpha=mask.astype(np.float32)/255;roi[:]=np.uint8(roi*(1-alpha[:,:,None])+eye_layer*alpha[:,:,None])
        cv2.ellipse(canvas,(cx,cy),(125,height),0,0,360,(80,75,70),3,cv2.LINE_AA)
        x=np.linspace(-110,110,40);inner=(x/110*sign+1)/2
        y=150-38*raise_+24*lower*inner-9*(1-(x/110)**2)
        points=np.column_stack([cx+x,y]).astype(np.int32);cv2.polylines(canvas,[points],False,(180,180,180),9,cv2.LINE_AA)
        squint=social['eyes'][eye].get('squint',0.)
        cv2.putText(canvas,f'Lid {opening:.0%}   Squint {squint:.0%}',(cx-125,365),
                    cv2.FONT_HERSHEY_SIMPLEX,.48,(190,190,190),1,cv2.LINE_AA)
    cv2.line(canvas,(365,395),(435,395),(140,140,140),4,cv2.LINE_AA)
    cv2.putText(canvas,caption[:80],(20,32),cv2.FONT_HERSHEY_SIMPLEX,.6,(235,235,235),1,cv2.LINE_AA)
    cv2.putText(canvas,status[:105],(20,465),cv2.FONT_HERSHEY_SIMPLEX,.42,(190,190,190),1,cv2.LINE_AA)
    return canvas


def project_face(face,eye_to_head,projection,width=768,height=768):
    half_width=.9;half_height=half_width*face.shape[0]/face.shape[1];inverse=np.linalg.inv(eye_to_head);corners=[]
    for x,y in [(-half_width,half_height),(half_width,half_height),(half_width,-half_height),(-half_width,-half_height)]:
        point=project(inverse@np.array([x,y,-2.,1.]),projection,width,height)
        if point is None:return np.full((height,width,3),30,np.uint8)
        corners.append(point)
    src=np.float32([[0,0],[face.shape[1]-1,0],[face.shape[1]-1,face.shape[0]-1],[0,face.shape[0]-1]])
    transform=cv2.getPerspectiveTransform(src,np.asarray(corners,np.float32))
    return cv2.warpPerspective(face,transform,(width,height),borderValue=(30,30,30))
