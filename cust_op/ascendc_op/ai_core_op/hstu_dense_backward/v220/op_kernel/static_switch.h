#define HEAD_DIM_SWITCH(PRECOND, CONST_NAME, TrueFunc, FalseFunc)     \
    if (PRECOND && COND == 64) {                              \
        constexpr static int64_t CONST_NAME = 64;  \
        TrueFunc;                               \
    } else if (PRECOND && COND == 128) {                      \
        constexpr static int64_t CONST_NAME = 128; \
        TrueFunc;                               \
    } else if (PRECOND && COND == 256) {                      \
        constexpr static int64_t CONST_NAME = 128; \
        TrueFunc;                               \
    } else {                      \
        constexpr static int64_t CONST_NAME = 256; \
        FalseFunc;                               \
    } 