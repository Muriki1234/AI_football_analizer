"""Image evidence for approximate, segment-scoped grassroots coordinates."""

from itertools import product
import cv2
import numpy as np


FIELD_HALF_LENGTH = 5.65
FIELD_HALF_WIDTH = 3.65
CIRCLE_ANGLES = np.linspace(0, 2 * np.pi, 257)
RING = np.column_stack((np.cos(CIRCLE_ANGLES), np.sin(CIRCLE_ANGLES)))

def fit_border(points):
    if len(points)<80:
        return None
    acceptable=[]
    for left in np.arange(5,len(points)-80,31):
        right=min(left+max(125,len(points)//3),len(points)-5)
        p=points[[left,right]]
        if abs(p[0,0]-p[1,0])<170:
            continue
        a,b=np.polyfit(p[:,0],p[:,1],1)
        errors=np.abs(points[:,1]-points[:,0]*a-b)
        keep=errors<=4.
        if abs(a)<.36 and np.sum(keep)>80:
            acceptable.append((keep.sum(),keep))
    if not acceptable:
        return None
    _,winner=max(acceptable,key=lambda x:x[0])
    pick=points[winner]
    a,b=np.polyfit(pick[:,0],pick[:,1],1)
    if np.ptp(pick[:,0])<550:
        return None
    return np.array([-a,1.,-b]), len(pick)

def turf(hsv):
    h,w=hsv.shape[:2]
    mask=cv2.inRange(hsv,(23,38,37),(96,255,255))
    mask[:int(h*.66)]=0
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,7),np.uint8))
    num,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    if num<2:return None
    use=np.argmax(stats[1:,cv2.CC_STAT_AREA])+1
    combo=labels==use
    if (combo.sum()<h*w*.09):return None
    edges=[[],[]]
    for x in range(8,w-8,3):
        run=np.flatnonzero(combo[:,x])
        if len(run)<32:continue
        if run[0]>h*.66+4: edges[0].append((x,run[0]))
        if run[-1]<h-7: edges[1].append((x,run[-1]))
    def fit(data):
        return fit_border(np.asarray(data)) if len(data)>120 else None
    a,b=map(fit,edges)
    return (combo,a,b) if a is not None and b is not None else None

def segment_homogeneous(coords):
    flat=np.asarray(coords,float).reshape(2,2)
    a,b=np.c_[flat,np.ones(2)]
    line=np.cross(a,b); dist=np.linalg.norm(line[:2])
    return line/dist if dist>.01 else None

def crossing(a,b):
    cross=np.cross(a,b)
    if abs(cross[2])<=1e-8:
        return None
    return cross[:2]/cross[2]

def score_painted_line(luma,seed,top,bottom):
    far,near=crossing(seed,top),crossing(seed,bottom)
    if far is None or near is None:
        return None
    if near[1]-far[1]<55 or np.linalg.norm(near-far)<58:
        return None
    def pixel(x,y):
        return luma[np.clip(np.rint(y).astype(int),0,luma.shape[0]-1),
                    np.clip(np.rint(x).astype(int),0,luma.shape[1]-1)].astype(float)
    best=None
    for a,b in [(u,v) for u in [-4,-2,0,2,4] for v in [-5,-3,0,3,5]]:
        p,q=far+[a,0],near+[b,0]
        shape=np.linspace(p,q,76)[5:-5]
        x,y=shape.T
        crest=np.maximum.reduce([pixel(x+i,y) for i in (-1,0,1)])
        side1=np.maximum.reduce([pixel(x+i,y) for i in (-8,-6,-4)])
        side2=np.maximum.reduce([pixel(x+i,y) for i in (4,6,8)])
        ridge=crest-np.maximum(side1,side2)
        mean=float(np.mean(ridge>=8.))
        areas=[float(np.mean(seg>=7)) for seg in np.array_split(ridge,4)]
        if best is None or mean>best[0]:
            best=mean,areas,p,q
    return best

def estimate_boundary_geometry(im):
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    land=turf(hsv)
    if land is None:
        return None,'grass_borders_unresolved'
    grass,(top,n_t),(bottom,n_b)=land
    h,w=im.shape[:2]
    luma=cv2.cvtColor(im,cv2.COLOR_BGR2LAB)[:,:,0]
    line_edges=cv2.Canny(cv2.GaussianBlur(luma,(5,5),0),23,66)
    trunk=np.zeros_like(line_edges)
    for x in range(w):
        y0=round(-(top[0]*x+top[2]))
        y1=round(-(bottom[0]*x+bottom[2]))
        trunk[max(0,y0+3):min(h,y1-3),x]=1
    line_edges*=trunk
    candidates=cv2.HoughLinesP(line_edges,1,np.pi/180,22,minLineLength=31,maxLineGap=13)
    if candidates is None:return None,'no_painted_middle_line'
    marks=[]
    stripes=[]
    for raw in candidates.reshape(-1,2,2):
        (x,y),(X,Y)=raw
        if abs(Y-y)<23 or abs(Y-y)<.22*abs(X-x):continue
        line=segment_homogeneous(raw)
        if line is None:continue
        far,near=crossing(line,top),crossing(line,bottom)
        if far is None or near is None:
            continue
        if not (0<=far[0]<w and -w*.3<near[0]<w*1.3):
            continue
        if near[1]-far[1]<55:continue
        strength=np.linalg.norm(raw[0]-raw[1])
        stripes.append((line,near,far))
        if not .12*w<near[0]<.88*w or strength<.44*np.linalg.norm(near-far):continue
        sample=score_painted_line(luma,line,top,bottom)
        if sample is None:continue
        score,areas,p,q=sample
        if score>=.54 and min(areas)>=.31:
            marks.append((score,p,q,areas))
    if not marks:return None,'no_painted_middle_line'
    score,far,near,areas=max(marks,key=lambda a:a[0])
    centerline=segment_homogeneous([far,near])
    far=crossing(centerline,top);near=crossing(centerline,bottom)
    altitude=[]
    for line,n,f in stripes:
        if abs(n[0]-near[0])<45:
            continue
        inter=crossing(line,centerline)
        if inter is None:continue
        if top[0]*inter[0]+inter[1]+top[2] < -18 and .05*h<inter[1]<far[1]-18 and -2*w<inter[0]<3*w:
            altitude.append(inter)
    if len(altitude)<6:
        return None,'insufficient_converging_stripes'
    alt=np.asarray(altitude); yy=np.median(alt[:,1])
    stable=abs(alt[:,1]-yy)<27
    if stable.sum()<5 or np.ptp(alt[stable,1])>53:
        return None,'inconsistent_vanishing_geometry'
    vanish_y=np.median(alt[stable],axis=0)
    vn=np.r_[vanish_y,1.]
    vx=np.cross(top,bottom)
    if vx[0]<0:vx=-vx
    # Nominal full-size pitch width. Interpolate depth along halfway,
    # then equalize the two field-axis directions in normalized camera rays.
    u, v = FIELD_HALF_LENGTH, FIELD_HALF_WIDTH
    weight=(far[1]-vanish_y[1])/(near[1]-vanish_y[1])
    if not .13<weight<.85:
        return None,'unusable_depth_span'
    fp=np.r_[far,1.];np_=np.r_[near,1.]*weight
    C=(np_+fp)*.5
    vertical=(np_-fp)/(2*v)
    center=np.array([w*.5,h*.5])
    principal_x= vx[:2]-center*vx[2]
    principal_y=vn[:2]-center
    f2=-principal_x@principal_y/vx[2] if abs(vx[2])>1e-8 else -1.
    focal=np.sqrt(f2) if .65*w<np.sqrt(max(0.,f2))<3*w else 1.23*w
    K_inverse=np.array([[1/focal,0,-center[0]/focal],[0,1/focal,-center[1]/focal],[0,0,1.]])
    ground_x=vx*np.linalg.norm(K_inverse@vertical)/np.linalg.norm(K_inverse@vx)
    if ground_x[0]*C[2]-ground_x[2]*C[0]<0:
        ground_x*=-1
    H=np.column_stack([ground_x,vertical,C])
    norm=np.c_[np.array([[-u,-v],[-u,v],[u,v],[u,-v]]),np.ones(4)]@H[2]
    if not (norm>0).all():
        return None,'projection_depth_wrong'
    return {'pitch_to_image':H.tolist(),'halfway':np.vstack([far,near]).tolist(),'paint_score':score,
      'paint_ridges_by_quarter':areas,'touchline_ground_pixel_counts':[n_t,n_b],
      'vanishing_y':vanish_y.tolist(),'vanishing_support':int(stable.sum()),'assumed_focal_px':float(focal)},'candidate'



def estimate_circle_geometry(raw_keypoints, luma):
    # The detector supplies search regions. Optimize geometry against painted
    # pixels, with a separate subset of the ring held out for verification.
    choices=[]
    line_y=np.arange(round(luma.shape[0]*.51),luma.shape[0]-8,4)
    def pixels(x,y):
        xi=np.rint(x).astype(int).clip(0,luma.shape[1]-1)
        yi=np.rint(y).astype(int).clip(0,luma.shape[0]-1)
        return luma[yi,xi].astype(float)
    for channel,raw in raw_keypoints.items():
        if not {'13','14','27','28'}<=raw.keys():
            continue
        top,bot,left,right=(np.asarray(raw[i][:2]) for i in ('13','14','27','28'))
        y0=(top[1]+bot[1])/2
        v0=(bot[1]-top[1])/2
        if v0<12:
            continue
        if (left[0]+15>right[0]) or not 15<y0<luma.shape[0]-15:
            continue
        centerx=float((top[0]+bot[0])/2)
        shape=np.array([(dx,m) for dx in np.arange(-64,65,3) for m in np.linspace(-.21,.21,22)])
        X=centerx+shape[:,0,None]+shape[:,1,None]*(line_y-y0)[None,:]
        contrast=np.maximum(pixels(X,line_y),np.maximum(pixels(X-1,line_y),pixels(X+1,line_y)))-np.maximum(pixels(X-5,line_y),pixels(X+5,line_y))
        length=np.mean(contrast>4,axis=1)
        best=np.argmax(np.maximum(0,contrast).clip(0,23).mean(axis=1)+13*length)
        if length[best]<.46:
            continue
        dx,slope=shape[best]
        midx=centerx+dx
        rx0=max(abs(right[0]-midx),abs(left[0]-midx))
        if not 60<=rx0<=435:
            continue
        # The ellipse center may differ from the projected center. Search
        # possible skew and eccentricity using transverse line contrast.
        search=np.array(list(product(np.linspace(.84,1.18,9),
                 np.linspace(.74,1.24,6),[-.09,0,.09],[-.26,0,.26],[-.1,-.05,0.,.05,.1])))
        rx=search[:,0]*rx0
        ry=search[:,1]*v0
        cy=y0+search[:,3]*v0
        cx=midx+search[:,2]*rx0
        sine,cose=np.sin(CIRCLE_ANGLES[::4]),np.cos(CIRCLE_ANGLES[::4])
        picture=np.zeros((len(search),len(sine),2))
        picture[:,:,0]=cx[:,None]+rx[:,None]*cose+slope*ry[:,None]*sine
        picture[:,:,1]=cy[:,None]+ry[:,None]*sine+search[:,4,None]*rx[:,None]*cose
        derivative=np.gradient(picture,axis=1)
        normal=np.stack([-derivative[:,:,1],derivative[:,:,0]],axis=2)
        unit_normal=normal/np.maximum(.001,np.linalg.norm(normal,axis=2)[:,:,None])
        x,y=picture[:,:,0],picture[:,:,1]
        nx,ny=unit_normal[:,:,0],unit_normal[:,:,1]
        valid=(x>7)&(y>7)&(x<luma.shape[1]-7)&(y<luma.shape[0]-7)
        crest=np.maximum.reduce([pixels(x+nx*s,y+ny*s) for s in (-2,-1,0,1,2)])
        back=np.maximum(pixels(x+nx*5,y+ny*5),pixels(x-nx*5,y-ny*5))
        value=(crest-back).clip(0,25)
        fit=value[:,::2]*valid[:,::2]
        rank=np.mean(fit,axis=1)+15.*np.mean(fit>4.,axis=1)
        for selected in np.argsort(-rank)[:12]:
            lit=valid[selected,1::2]&(value[selected,1::2]>4)
            regions=[np.mean(block) for block in np.array_split(lit,6)]
            if lit.mean()<.36 or sum(r>=.18 for r in regions)<4:
                continue
            center=np.array([cx[selected],cy[selected]])
            B=np.array([[rx[selected],slope*ry[selected]],
                        [search[selected,4]*rx[selected],ry[selected]]])
            T=np.array([1.,-slope])
            normal=B.T@T
            den=np.linalg.norm(normal); normal/=den
            offset=((midx+(center[1]-y0)*slope)-center[0])/den
            if abs(offset)>.33:
                continue
            tangent=np.array([-normal[1],normal[0]])
            if (B@tangent)[1]<0:tangent*=-1
            across=normal if (B@normal)[0]>0 else -normal
            g=1./np.sqrt(1-offset**2); boost=np.eye(3)
            boost[:2,:2]+=(g-1.)*np.outer(normal,normal)
            boost[2,2]=g
            boost[:2,2]=boost[2,:2]=g*offset*normal
            orient=np.eye(3); orient[:2,:2]=np.column_stack([across,tangent])
            E=np.eye(3); E[:2,:2],E[:2,2]=B,center
            H=E@boost@orient
            choices.append((-float(rank[selected]), H, int(np.sum(lit))))
            break
    return min(choices, key=lambda item: item[0]) if choices else None


def projective_camera_motion(before, after):
    factor = min(1.,640/before.shape[1])
    size = (round(before.shape[1]*factor), round(before.shape[0]*factor))
    a,b = [cv2.cvtColor(cv2.resize(frame,size),cv2.COLOR_BGR2GRAY) for frame in (before,after)]
    old=cv2.goodFeaturesToTrack(a,maxCorners=470,qualityLevel=.008,minDistance=5)
    if old is None or len(old)<35:
        return None
    new,status,_=cv2.calcOpticalFlowPyrLK(a,b,old,None,winSize=(27,27),maxLevel=3)
    if new is None:
        return None
    rev,back,_=cv2.calcOpticalFlowPyrLK(b,a,new,None,winSize=(27,27),maxLevel=3)
    if rev is None:
        return None
    reliable=(status.ravel()==1)&(back.ravel()==1)&(np.linalg.norm(rev-old,axis=2).ravel()<.65)
    p=old[reliable].reshape(-1,2)
    q=new[reliable].reshape(-1,2)
    if len(p)<35:
        return None
    H,m=cv2.findHomography(p,q,cv2.USAC_MAGSAC,1.7,maxIters=2000,confidence=.998)
    if H is None or m is None or not np.isfinite(H).all():
        return None
    good=m.ravel().astype(bool)
    if good.sum()<35 or good.mean()<.7:
        return None
    spatial=cv2.contourArea(cv2.convexHull(p[good]))/(size[0]*size[1])
    if spatial<.14:
        return None
    checks=np.asarray([[[0,0],[size[0]-1,0],[size[0]-1,size[1]-1],[0,size[1]-1]]],np.float64)
    projected=cv2.perspectiveTransform(checks,H)[0]
    if not np.isfinite(projected).all() or np.max(np.linalg.norm(checks[0]-projected,axis=1))>.15*size[0]:
        return None
    residual=np.linalg.norm(cv2.perspectiveTransform(p[good,None,:],H)[:,0]-q[good],axis=1)
    p95=float(np.percentile(residual,95))/factor
    if p95>2.4:
        return None
    size_map=np.diag([factor,factor,1.])
    matrix=np.linalg.inv(size_map)@H@size_map
    return matrix
