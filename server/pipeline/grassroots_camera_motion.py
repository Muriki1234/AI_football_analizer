"""Estimate background motion between frames for grassroots projection."""

import math
import cv2
import numpy as np


def background_affine(before, after, excluded=()):
    if before.shape != after.shape or min(before.shape[:2]) < 32:
        return dict(valid=False,reason='background_geometry_unavailable')
    height,width=before.shape[:2]
    factor=min(1.,640/width)
    size=(round(width*factor),round(height*factor))
    a=cv2.cvtColor(cv2.resize(before,size),cv2.COLOR_BGR2GRAY)
    b=cv2.cvtColor(cv2.resize(after,size),cv2.COLOR_BGR2GRAY)
    mask=np.full(a.shape,255,np.uint8)
    for box in excluded:
        x1,y1,x2,y2=np.asarray(box,dtype=float)*factor
        cv2.rectangle(mask,(max(0,int(x1)-3),max(0,int(y1)-3)),
                      (min(size[0]-1,math.ceil(x2)+3),min(size[1]-1,math.ceil(y2)+3)),0,-1)
    old=cv2.goodFeaturesToTrack(a,maxCorners=300,qualityLevel=.015,minDistance=7,mask=mask)
    if old is None or len(old)<20:return dict(valid=False,reason='background_features_insufficient')
    new,status,_=cv2.calcOpticalFlowPyrLK(a,b,old,None,winSize=(21,21),maxLevel=3)
    if new is None:return dict(valid=False,reason='background_flow_unavailable')
    back,back_status,_=cv2.calcOpticalFlowPyrLK(b,a,new,None,winSize=(21,21),maxLevel=3)
    if back is None:return dict(valid=False,reason='background_reverse_flow_unavailable')
    eligible=(status.ravel()==1)&(back_status.ravel()==1)&(np.linalg.norm(back-old,axis=2).ravel()<.8)
    p=old[eligible].reshape(-1,2);q=new[eligible].reshape(-1,2)
    if len(p)<20:return dict(valid=False,reason='background_tracks_insufficient')
    matrix,inliers=cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=1.,maxIters=1000,confidence=.99)
    if matrix is None or inliers is None:return dict(valid=False,reason='background_fit_unavailable')
    selected=inliers.ravel().astype(bool);points=p[selected]
    if (selected.sum()<20 or selected.mean()<.6 or np.ptp(points[:,0])<.35*size[0]
            or np.ptp(points[:,1])<.15*size[1]):
        return dict(valid=False,reason='background_fit_not_spatially_supported')
    scale=math.hypot(matrix[0,0],matrix[0,1])
    if not .95<=scale<=1.05:return dict(valid=False,reason='background_scale_discontinuity')
    residual=np.linalg.norm(points@matrix[:,:2].T+matrix[:,2]-q[selected],axis=1)/factor
    matrix[:,2]/=factor
    return dict(valid=True,matrix=matrix.tolist(),inliers=int(selected.sum()),
                inlier_ratio=float(selected.mean()),p95_error_px=float(np.percentile(residual,95)))
