import numpy as np
from scipy.optimize import linear_sum_assignment

STATUSES={'correct':'CORRECT','wrong':'WRONG','none':'NONE'}
COLORS={'blue','white','yellow','red','orange'}

def spatial_score(person,box,convention,head_fraction=.55):
    p=np.asarray(person,dtype=float).copy()
    if convention=='head':
        p[3]=p[1]+head_fraction*(p[3]-p[1])
    overlap=np.maximum(0,np.minimum(p[2:],box[2:])-np.maximum(p[:2],box[:2]))
    intersection=float(np.prod(overlap))
    area=max(1,float(np.prod(box[2:]-box[:2])))
    pa=max(1,float(np.prod(p[2:]-p[:2])))
    ios=intersection/min(area,pa)
    center=(box[:2]+box[2:])/2
    inside=float(np.all(center>=p[:2]) and np.all(center<=p[2:]))
    distance=np.linalg.norm((center-(p[:2]+p[2:])/2)/np.maximum(1,p[2:]-p[:2]))
    if ios < .35 or not inside:
        return 0
    return .5*ios+.25*inside+.25*max(0,1-distance)

def associate(people,detections,names,convention,scopes=None,head_fraction=.55,minimum_score=.55):
    if convention not in {'head','person'}:
        raise ValueError('Dataset box convention must be explicitly verified')
    # Match colors and status independently so one person can own both.
    for allowed,is_status in [(set(STATUSES),True),(COLORS,False)]:
        candidates=[d for d in detections if names[d.class_id] in allowed]
        if not candidates or not people:
            continue
        scope=lambda d: (scopes or {}).get(names[d.class_id],convention if is_status else 'head')
        scores=np.array([[spatial_score(p.box,d.box,scope(d),head_fraction)*d.confidence
                          for d in candidates] for p in people])
        for i,j in zip(*linear_sum_assignment(-scores)):
            d,p=candidates[j],people[i]
            geometry=spatial_score(p.box,d.box,scope(d),head_fraction)
            if geometry < minimum_score:
                continue
            if is_status:
                p.status=STATUSES[names[d.class_id]]
                p.helmet_confidence=d.confidence
                p.association_confidence=geometry
                p.helmet_box=d.box.copy()
            else:
                p.color=names[d.class_id]
                p.color_box=d.box.copy()
    return people
