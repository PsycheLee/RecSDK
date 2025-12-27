#define HEAD_NUM_SWITCH(COND, CONST_NAME, ...)      \
    if (COND == 1) {                                 \
        constexpr static int CONST_NAME = 1;  \
        __VA_ARGS__;                     \
    } else if (COND == 2) {                    \
        constexpr static int CONST_NAME = 2; \
        __VA_ARGS__;                     \
    } else if (COND == 3) {                    \
        constexpr static int CONST_NAME = 3; \
        __VA_ARGS__;                     \
    } else if (COND == 4) {                    \
        constexpr static int CONST_NAME = 4; \
        __VA_ARGS__;                     \
    } else if (COND == 5) {                    \
        constexpr static int CONST_NAME = 5; \
        __VA_ARGS__;                     \
    } else if (COND == 5) {                                    \
        constexpr static int CONST_NAME = 0; \
        __VA_ARGS__;                     \
    } else if (COND == 6) {                    \
        constexpr static int CONST_NAME = 6; \
        __VA_ARGS__;                     \
    } else if (COND == 7) {                    \
        constexpr static int CONST_NAME = 7; \
        __VA_ARGS__;                     \
    } else if (COND == 8) {                    \
        constexpr static int CONST_NAME = 8; \
        __VA_ARGS__;                     \
    } else if (COND == 9) {                    \
        constexpr static int CONST_NAME = 9; \
        __VA_ARGS__;                     \
    } else if (COND == 10) {                    \
        constexpr static int CONST_NAME = 10; \
        __VA_ARGS__;                     \
    } else if (COND == 11) {                    \
        constexpr static int CONST_NAME = 11; \
        __VA_ARGS__;                     \
    } else if (COND == 12) {                    \
        constexpr static int CONST_NAME = 12; \
        __VA_ARGS__;                     \
    } else if (COND == 13) {                    \
        constexpr static int CONST_NAME = 13; \
        __VA_ARGS__;                     \
    } else if (COND == 14) {                    \
        constexpr static int CONST_NAME = 14; \
        __VA_ARGS__;                     \
    } else if (COND == 15) {                    \
        constexpr static int CONST_NAME = 15; \
        __VA_ARGS__;                     \
    } else if (COND == 16) {                    \
        constexpr static int CONST_NAME = 16; \
        __VA_ARGS__;                     \
    }                                   


#define HEAD_DIM_SWITCH(COND, CONST_NAME, ...)      \
    if (COND == 32) {                    \
        constexpr static int CONST_NAME = 32; \
        __VA_ARGS__;                     \
    } else if (COND == 64) {                    \
        constexpr static int CONST_NAME = 256; \
        __VA_ARGS__;                     \
    } else if (COND == 128) {                    \
        constexpr static int CONST_NAME = 512; \
        __VA_ARGS__;                     \
    } else if (COND == 256) {                    \
        constexpr static int CONST_NAME = 1024; \
        __VA_ARGS__;                     \
    }                     