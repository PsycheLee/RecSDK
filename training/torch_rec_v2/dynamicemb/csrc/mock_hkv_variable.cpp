#include "mock_hkv_variable.h"

#include "utils.h"
#include <stdexcept>


namespace dyn_emb {

template <typename KeyType, typename ValueType, EvictStrategy Strategy>
HKVVariable<KeyType, ValueType, Strategy>::HKVVariable(
              DataType keyType, DataType valueType, int64_t dim,
              int64_t initCapacity, size_t maxCapacity,
              size_t maxHbmForVectors, size_t maxBucketSize,
              float maxLoadFactor, int blockSize,
              int ioBlockSize, int deviceId,
              bool ioByCpu, bool useConstantMemory,
              int reservedKeyStartBit,
              size_t numOfBucketsPerAlloc,
              const InitializerArgs &initializerArgs,
              const SafeCheckMode safeCheckMode,
              const OptimizerType optimizerType)
    : dim_(dim), maxCapacity_(maxCapacity), initializerArgs_(initializerArgs),
      keyType_(keyType), valueType_(valueType),
      safeCheckMode_(safeCheckMode), optimizerType_(optimizerType) {
  if (dim <= 0) {
    throw std::invalid_argument("dimension must > 0 but got " +
                                std::to_string(dim));
  }

}


template <typename KeyType, typename ValueType, EvictStrategy Strategy>
HKVVariable<KeyType, ValueType, Strategy>::~HKVVariable() {

}

size_t dim_;
  size_t maxCapacity_;
  const InitializerArgs initializerArgs_;

  DataType keyType_;
  DataType valueType_;
  SafeCheckMode safeCheckMode_;
  OptimizerType optimizerType_;


template <typename KeyType, typename ValueType, EvictStrategy Strategy>
int64_t HKVVariable<KeyType, ValueType, Strategy>::GetMaxCapacity() {
  return maxCapacity_;
}

template <typename KeyType, typename ValueType, EvictStrategy Strategy>
DataType HKVVariable<KeyType, ValueType, Strategy>::GetKeyType() {
  return keyType_;
}

template <typename KeyType, typename ValueType, EvictStrategy Strategy>
DataType HKVVariable<KeyType, ValueType, Strategy>::GetValueType() {
  return valueType_;
}

template <typename KeyType, typename ValueType, EvictStrategy Strategy>
EvictStrategy HKVVariable<KeyType, ValueType, Strategy>::GetEvictStrategy() const {
  return Strategy;
}

template <typename KeyType, typename ValueType, EvictStrategy Strategy>
const InitializerArgs &
HKVVariable<KeyType, ValueType, Strategy>::GetInitializerArgs() const {
  return initializerArgs_;
}

// 2 × 3 = 6 种组合全部给出实例化
template class HKVVariable<int64_t,  float, EvictStrategy::kLru>;
template class HKVVariable<int64_t,  float, EvictStrategy::kCustomized>;
template class HKVVariable<int64_t,  float, EvictStrategy::kLfu>;
template class HKVVariable<uint64_t, float, EvictStrategy::kLru>;
template class HKVVariable<uint64_t, float, EvictStrategy::kCustomized>;
template class HKVVariable<uint64_t, float, EvictStrategy::kLfu>;

} // namespace dyn_emb
