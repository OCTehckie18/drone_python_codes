from plutocontrol import Pluto
import time


def land(self) -> None:
    print("Land")
    with self._lock:
        self.command_type = self.LAND


drone = Pluto()
print("Connecting to drone")

drone.connect()
time.sleep(2)

drone.arm()
time.sleep(3)

drone.take_off()
time.sleep(1)

for _ in range(50):
    drone.increase_height()
    time.sleep(0.05)

print("Hovering")
time.sleep(5)

print("Landing the drone")
drone.land()
time.sleep(5)

drone.disconnect()
