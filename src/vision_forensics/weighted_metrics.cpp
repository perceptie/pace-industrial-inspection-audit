#include <cstdint>
#include <cstddef>

// The score order and tied-score boundaries are prepared once per fitted model.
// Within each replicate, the Mann-Whitney numerator counts negative mass below
// each positive and gives half credit to negative mass tied with that positive.
extern "C" void evaluate(int draws, int n, const uint16_t* counts, const int32_t* order,
                         const uint8_t* labels, const uint8_t* positive_predictions,
                         const uint8_t* tie_end, const double* squared_errors, double* result) {
    for (int b=0; b<draws; ++b) {
        auto w = counts + static_cast<size_t>(b)*n;
        int positives=0, negatives=0, tp=0, fp=0, tied_pos=0, tied_neg=0;
        double correct_pairs=0, sse=0;
        for (int j=0; j<n; ++j) {
            int mass=w[order[j]];
            if (labels[j]) {
                tied_pos += mass;
                tp += positive_predictions[j]*mass;
            } else {
                tied_neg += mass;
                fp += positive_predictions[j]*mass;
            }
            sse += mass*squared_errors[j];
            if (tie_end[j]) {
                correct_pairs += tied_pos*(negatives+.5*tied_neg);
                positives += tied_pos;
                negatives += tied_neg;
                tied_neg=0;
                tied_pos=0;
            }
        }
        double* dest=result+static_cast<size_t>(b)*5;
        dest[0]=.5*(static_cast<double>(tp)/positives + static_cast<double>(negatives-fp)/negatives);
        dest[1]=correct_pairs/(static_cast<double>(positives)*negatives);
        dest[2]=2.*tp/(positives+tp+fp);
        dest[3]=sse/(positives+negatives);
        dest[4]=static_cast<double>(positives-tp+fp)/(positives+negatives);
    }
}
