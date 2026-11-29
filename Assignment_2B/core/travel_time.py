"""Flow -> speed -> travel time, per the 'Traffic Flow to Travel Time Conversion v1.0' spec."""
import math

# flow = A*s^2 + B*s. The conversion document prints A = -1.4648375; -93.75^2 / (4 * 1500) = -1.46484375 puts the
# top of the curve exactly at its stated capacity (1500 veh/h at 32 km/h). The difference is under 0.1 km/h.
A, B = -1.46484375, 93.75
SPEED_LIMIT = 60.0              # km/h
INTERSECTION_DELAY = 30.0       # seconds per controlled intersection

def flow_to_speed(flow_per_hour, speed_limit=SPEED_LIMIT):
    """Speed (km/h) from hourly flow. Uses the under-capacity (green) branch."""
    if flow_per_hour <= 0:
        return speed_limit
    disc = max(0.0, B*B + 4*A*flow_per_hour)             # B^2 + 4*A*flow
    speed = (-B - math.sqrt(disc)) / (2 * A)             # larger root (under capacity)
    return min(speed, speed_limit)                       # at 60 km/h: capped for 351 veh/h and below

def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 6371.0 * 2 * math.asin(math.sqrt(a))

def travel_time_seconds(distance_km, flow_15min, speed_limit=SPEED_LIMIT, delay=INTERSECTION_DELAY):
    """Edge cost A->B.
    Args:
        distance_km: distance in km between SCATS site A and site B.
        flow_15min: accumulated 15-min vehicle count at the END site B.
    """
    speed = flow_to_speed(flow_15min * 4, speed_limit)   # 15-min count -> veh/h
    return (distance_km / speed) * 3600 + delay
