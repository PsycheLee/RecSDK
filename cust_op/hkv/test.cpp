#include <iostream>

using namespace std;

enum DataSize {
  BYTE_1 = 1,
  BYTE_2 = 2,
  BYTE_4 = 4,
  BYTE_8 = 8
};

#define DISPATCH_VALUE_SIZE(value_size)                                \
  do {                                                                         \
    switch (value_size) {                                                     \
      case BYTE_1: {                                                           \
        using DTYPE = int8_t;                                                  \
        break;                                                                 \
      }                                                                        \
      case BYTE_2: {                                                           \
        using DTYPE = int16_t;                                                 \
        break;                                                                 \
      }                                                                        \
      case BYTE_4: {                                                           \
        using DTYPE = int32_t;                                                 \
        break;                                                                 \
      }                                                                        \
      case BYTE_8: {                                                           \
        using DTYPE = int64_t;                                                 \
        break;                                                                 \
      }                                                                        \
      default:                                                                 \
        break;                                                                 \
    }                                                                          \
  } while (0)


template<typename T>
void func(T t) {
  cout << sizeof(t) << endl;
}


int main()
{
  DISPATCH_VALUE_SIZE()
}