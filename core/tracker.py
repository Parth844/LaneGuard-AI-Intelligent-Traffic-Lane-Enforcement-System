import math
import cv2

class EnhancedTracker:
    def __init__(self, dist_threshold=50):
        self.center_points = {}  # {id: (cx, cy)}
        self.id_count = 0
        self.dist_threshold = dist_threshold
        # Zone states: {id: [entered_z1, entered_z2, violation_flag]}
        self.zone_states = {} 

    def update(self, objects_rect):
        objects_bbs_ids = []

        for rect in objects_rect:
            x1, y1, x2, y2 = rect
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            same_object_detected = False
            for id, pt in self.center_points.items():
                dist = math.hypot(cx - pt[0], cy - pt[1])

                if dist < self.dist_threshold:
                    self.center_points[id] = (cx, cy)
                    objects_bbs_ids.append([x1, y1, x2, y2, id])
                    same_object_detected = True
                    break

            if not same_object_detected:
                self.center_points[self.id_count] = (cx, cy)
                self.zone_states[self.id_count] = {"z1": False, "z2": False, "violation": False}
                objects_bbs_ids.append([x1, y1, x2, y2, self.id_count])
                self.id_count += 1

        # Cleanup
        active_ids = {bb[4] for bb in objects_bbs_ids}
        self.center_points = {k: v for k, v in self.center_points.items() if k in active_ids}
        # We keep zone_states a bit longer or cleanup wisely
        self.zone_states = {k: v for k, v in self.zone_states.items() if k in active_ids}
        
        return objects_bbs_ids

    def check_zones(self, obj_id, cx, cy, z1_poly, z2_poly):
        """
        Logic:
        - If cx,cy in Z1 -> set z1=True
        - If cx,cy in Z2:
            - If z1 is False -> VIOLATION (skipped Z1)
            - else -> OK
        """
        state = self.zone_states.get(obj_id)
        if not state: return False
        
        in_z1 = cv2.pointPolygonTest(z1_poly, (float(cx), float(cy)), False) >= 0
        in_z2 = cv2.pointPolygonTest(z2_poly, (float(cx), float(cy)), False) >= 0
        
        if in_z1:
            state["z1"] = True
            
        if in_z2:
            if not state["z1"]:
                state["violation"] = True
            state["z2"] = True
            
        return state["violation"]
