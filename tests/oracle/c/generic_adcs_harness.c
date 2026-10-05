/* Our harness (MIT, this repo) for a NUMERIC comparison with nasa-itc/generic_adcs fsw/shared/generic_adcs_utilities.c.
 * generic_adcs has no licence file ("all rights reserved"): READ AND CITE ONLY. Nothing from it is copied here;
 * this file only calls four of its functions through its own header, and the NASA source is compiled in place
 * (read-only) into pytest's temporary directory by tests/oracle/test_oracle_generic_adcs.py.
 *
 * stdin lines:   Q q0 q1 q2 q3 v0 v1 v2        ->  QxV x y z | QTxV x y z | C c00 .. c22
 *                S a0 a1 a2 theta               ->  C c00 .. c22            (SimpRot)
 */
#include <stdio.h>
#include "generic_adcs_utilities.h"

int main(void) {
    char tag;
    while (scanf(" %c", &tag) == 1) {
        if (tag == 'Q') {
            double q[4], v[3], a[3], b[3], c[3][3];
            if (scanf("%lf %lf %lf %lf %lf %lf %lf", &q[0], &q[1], &q[2], &q[3], &v[0], &v[1], &v[2]) != 7) return 2;
            QxV(q, v, a);
            QTxV(q, v, b);
            Q2C(q, c);
            printf("QxV %.17g %.17g %.17g | QTxV %.17g %.17g %.17g | C", a[0], a[1], a[2], b[0], b[1], b[2]);
            for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) printf(" %.17g", c[i][j]);
            printf("\n");
        } else if (tag == 'S') {
            double ax[3], th, c[3][3];
            if (scanf("%lf %lf %lf %lf", &ax[0], &ax[1], &ax[2], &th) != 4) return 2;
            SimpRot(ax, th, c);
            printf("C");
            for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) printf(" %.17g", c[i][j]);
            printf("\n");
        } else {
            return 3;
        }
    }
    return 0;
}
