// Host test for the actual quantized CNN, output adaptation and DTW code.
#include "Adapt.h"
#include <cstdio>
int main() {
    using namespace personal;
    if (!cnnTest()) return 1;
    if (!fitAZ()) return 2;
    if (AZ_COUNT != 312) return 3;
    for(int i=0;i<48;i++) for(int c=0;c<6;c++)
        refined[i][c]=bankD[0][i*6+c];
    if (distance(bankD[0]) != 0.0f) return 4;
    std::printf("PASS: CNN probes, DTW identity and boot training (Joint loss %.5f to %.5f)\n",startCE,endCE);
}
