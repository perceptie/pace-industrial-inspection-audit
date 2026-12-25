// Separate processes isolate RSS for a full rebuild and a resident index update.
#define main original_pace_main
#include "engine/src/pace_cpp.cpp"
#undef main
int main(int argc, char** argv) {
    if (argc != 6) return 2;
    auto work = load(argv[1]);
    ifstream f(argv[2], ios::binary | ios::ate);
    if (!f || f.tellg() <= 0) return 2;
    vector<uint32_t> ids(static_cast<size_t>(f.tellg()) / sizeof(uint32_t));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(ids.data()), ids.size() * sizeof(uint32_t));
    const string kind = argv[3], mode = argv[5];
    const int trial = stoi(argv[4]);
    const size_t capacity = work.units.size() + ids.size();
    work.units.reserve(capacity);
    work.s.reserve(2 * capacity);
    double start;
    string result;
    if (mode == "ivm") {
        auto state = rebuild(work, capacity);
        start = now();
        mutate(work, ids, kind, trial, &state);
        result = state.report();
    } else if (mode == "rebuild") {
        mutate(work, ids, kind, trial, nullptr);
        start = now();
        result = rebuild(work, work.units.size()).report();
    } else return 2;
    cout << setprecision(15) << "{\"seconds\":" << now()-start
         << ",\"result\":" << result << "}\n";
}

