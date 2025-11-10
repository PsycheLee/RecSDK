#include <cstddef>

template <class T>
T RoundUp8(const T value)
{
    const T roundSize = 8;
    return (value / roundSize + 1) * roundSize;
}

template <class K, class S>
void CreateContinuousKeys(K *hostKeys, S *hostScores, const size_t keyNum,
                          const K start = 0, int freqRange = 1000) {
  for (K i = 0; i < keyNum; i++) {
    hostKeys[i] = start + static_cast<K>(i);
    if (hostScores != nullptr) {
        hostScores[i] = hostKeys[i] % freqRange;
    }
  }
}

template <class K, class V>
void InitValueUsingKey(K* hostKeys, V* hostValues, const size_t keyNum,
                          size_t dim) {
  for (size_t i = 0; i < keyNum; i++) {
    for (size_t j = 0; j < dim; j++) {
      hostValues[i * dim + j] = static_cast<V>(hostKeys[i] * 0.00001);
    }
  }
}