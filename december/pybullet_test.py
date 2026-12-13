import time
import pybullet as p

cid = p.connect(p.GUI)
p.setGravity(0, 0, -9.81, physicsClientId=cid)

while p.isConnected(cid):
    p.stepSimulation(physicsClientId=cid)
    time.sleep(1.0 / 240.0)