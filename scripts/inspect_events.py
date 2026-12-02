import sqlite3
import json
import os

def main():
    db_path = '/home/pi/edge-rtsp-ai/data/database/edge_rtsp.db'
    if not os.path.exists(db_path):
        db_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../data/database/edge_rtsp.db'))
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute("SELECT event_id, camera_id, class_name, confidence, model_results, attributes FROM events ORDER BY start_time DESC LIMIT 4")
    rows = c.fetchall()
    print(f"Total inspected: {len(rows)}")
    for row in rows:
        eid, cid, cls, conf, m_res_str, attr_str = row
        print(f"\n[{eid}] {cid} - {cls} ({conf*100:.0f}%)")
        m_res = json.loads(m_res_str or "{}")
        attrs = json.loads(attr_str or "{}")
        print("  Attributes:", attrs)
        for k, v in m_res.items():
            if v:
                print(f"  {k}:", [(d.get("class_name"), f"{d.get('confidence',0)*100:.0f}%") for d in v])

if __name__ == '__main__':
    main()
