from __future__ import annotations
import json, time
from dataclasses import dataclass
from multiprocessing import resource_tracker, shared_memory
from typing import Any, Iterable
import numpy as np
from ..types import Action, ObjectState

class UnitreeJsonSharedMemory:
    """Use Fabian's existing JSON SHM without owning or unlinking it."""
    def __init__(self, name: str):
        self.name=name; self.shm=shared_memory.SharedMemory(name=name, create=False)
        try: resource_tracker.unregister(self.shm._name, "shared_memory")
        except Exception: pass
    @classmethod
    def attach(cls, name):
        try: return cls(name)
        except FileNotFoundError: return None
    def read(self):
        for _ in range(3):
            n1=int.from_bytes(self.shm.buf[4:8],"little")
            if n1<=0 or n1>len(self.shm.buf)-8: return None
            raw=bytes(self.shm.buf[8:8+n1]); n2=int.from_bytes(self.shm.buf[4:8],"little")
            if n1!=n2: continue
            try:
                value=json.loads(raw.decode("utf-8")); return value if isinstance(value,dict) else {"value":value}
            except (UnicodeDecodeError,json.JSONDecodeError): time.sleep(.001)
        return None
    def write(self, value):
        raw=json.dumps(value).encode()
        if len(raw)>len(self.shm.buf)-8: raise ValueError(f"Payload exceeds {self.name} capacity")
        self.shm.buf[8:8+len(raw)]=raw
        self.shm.buf[0:4]=(int(time.time())&0xFFFFFFFF).to_bytes(4,"little")
        self.shm.buf[4:8]=len(raw).to_bytes(4,"little")
    def close(self): self.shm.close()

def _decode(value):
    if isinstance(value,str):
        try: return _decode(json.loads(value))
        except (json.JSONDecodeError,TypeError): return value
    if isinstance(value,dict): return {str(k):_decode(v) for k,v in value.items()}
    if isinstance(value,list): return [_decode(v) for v in value]
    return value
def _walk(value,path=()):
    yield path,value
    if isinstance(value,dict):
        for k,v in value.items(): yield from _walk(v,path+(str(k),))
    elif isinstance(value,list):
        for i,v in enumerate(value): yield from _walk(v,path+(str(i),))
def _vec(value,sizes):
    try: arr=np.asarray(value,dtype=float)
    except (TypeError,ValueError): return None
    if arr.ndim>=2 and arr.shape[0]==1: arr=arr[0]
    arr=arr.reshape(-1)
    return arr if arr.size in sizes and np.all(np.isfinite(arr)) else None

@dataclass
class ExtractedFrame:
    task_name:str; objects:dict[str,ObjectState]; action:Action|None; raw_state:dict[str,Any]

class AutoStateExtractor:
    POS=("root_pos_w","position","pos","root_position"); QUAT=("root_quat_w","quaternion","quat","root_orientation")
    LIN=("root_lin_vel_w","linear_velocity","lin_vel"); ANG=("root_ang_vel_w","angular_velocity","ang_vel")
    def __init__(self,aliases): self.aliases={k:[a.lower() for a in v] for k,v in aliases.items()}
    @staticmethod
    def _field(node,keys,sizes):
        lower={str(k).lower():v for k,v in node.items()}
        for key in keys:
            if key in lower:
                result=_vec(lower[key],sizes)
                if result is not None:return result
        return None
    def _candidate(self,data,aliases):
        ranked=[]
        for path,node in _walk(data):
            if not isinstance(node,dict):continue
            text="/".join(path).lower(); score=max((len(a) for a in aliases if a in text),default=0)
            if score and self._field(node,self.POS,(3,7,13)) is not None: ranked.append((score,node))
        return max(ranked,key=lambda x:x[0])[1] if ranked else None
    def extract_objects(self,payload):
        data=_decode(payload.get("init_state",payload)); result={}
        for canonical,aliases in self.aliases.items():
            node=self._candidate(data,aliases)
            if node is None:continue
            pos=self._field(node,self.POS,(3,7,13)); quat=self._field(node,self.QUAT,(4,7,13))
            if pos is not None and pos.size>3: quat=pos[3:7] if quat is None else quat; pos=pos[:3]
            if quat is not None and quat.size>4: quat=quat[3:7] if quat.size>=7 else quat[:4]
            lin=self._field(node,self.LIN,(3,6,13)); ang=self._field(node,self.ANG,(3,6,13))
            if lin is not None and lin.size>3:lin=lin[:3]
            if ang is not None and ang.size>3:ang=ang[-3:]
            if pos is not None and quat is not None: result[canonical]=ObjectState.create(pos,quat,lin,ang)
        return result
    @staticmethod
    def extract_action(payload):
        if not payload:return None
        for path,value in _walk(payload):
            if path and path[-1].lower() in ("actions","action","joint_positions","joint_pos","q","cmd"):
                try: arr=np.asarray(value,dtype=float).reshape(-1)
                except (TypeError,ValueError):continue
                if arr.size and np.all(np.isfinite(arr)):return Action.create(arr,extras={"source_path":"/".join(path)})
        return None

DEFAULT_ALIASES={"red_block":["red_block","redblock","red_cube","redcube"],"yellow_block":["yellow_block","yellowblock","yellow_cube","yellowcube"],"green_block":["green_block","greenblock","green_cube","greencube"]}
