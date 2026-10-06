# Conformance: bno055 via `twin` driver

Model: Bosch BNO055. Run: 2026-10-05T03:33:48+00:00. Overall: **PASS**.

| Test | Dimension | Result | Detail |
|---|---|---|---|
| lifecycle is idempotent | protocol | pass | state running |
| caps() describes the device | protocol | pass | Bosch BNO055 |
| returns ImuSample with provenance | protocol | pass | 200 samples, source=twin |
| accel magnitude is 1 g at rest (m/s^2, not mg) | units | pass | |a| = 9.85 m/s^2 |
| magnetic field magnitude 20-70 uT | units | pass | |B| = 42.0 uT |
| temperature plausible | units | pass | 15.0 C |
| quaternion has unit norm | units | pass | 200 fused samples |
| gyro noise at rest is sensor-like (< 0.5 dps) | statistics | pass | sigma [0.066, 0.066, 0.066] dps (std [0.099, 0.101, 0.1]) |
| values are not frozen | statistics | pass | 72 distinct |
| timestamps never go backwards | timing | pass | span 2.28 s |
| sequence numbers strictly increase | timing | pass | 0..199 |
| bad-quality samples <= 2 % in a clean run | faults | pass | 0 of 200 bad |
| health counters are readable | faults | pass | {"state": "running", "bus_errors": 0, "retries": 0, "dropped": 0, "duplicates": 0, "out_of_order": 0, "flagged": 0, "last_good_t": 2.3349852000028477, "last_error": "", "resets": 0} |
| gravity direction matches the fused attitude | physics | pass | |g_body(q) - a| = 0.03 m/s^2 |
| stop is idempotent | protocol | pass | ok |

| Dimension | Score |
|---|---|
| protocol | 100 |
| units | 100 |
| statistics | 100 |
| timing | 100 |
| faults | 100 |
| physics | 100 |
