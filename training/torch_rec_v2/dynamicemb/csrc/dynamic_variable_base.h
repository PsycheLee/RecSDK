#ifndef DYNAMIC_VARIABLE_BASE_H
#define DYNAMIC_VARIABLE_BASE_H
#include "utils.h"
#include <string>
#include <memory>
namespace dyn_emb {

struct InitializerArgs {
  const std::string mode_;
  float mean_;
  float stdDev_;
  float lower_;
  float upper_;
  float value_;
  InitializerArgs(const std::string &mode, float mean, float stdDev,
                  float lower, float upper, float value)
      : mode_(mode), mean_(mean), stdDev_(stdDev), lower_(lower),
      upper_(upper), value_(value) {}
  InitializerArgs()
      : InitializerArgs("uniform", 0.0f, 1.0f, 0.0f, 1.0f, 0.0f) {}
};

class DynamicVariableBase {
public:
  virtual ~DynamicVariableBase() = default;

  virtual int64_t GetMaxCapacity() = 0;

  virtual DataType GetKeyType() = 0;
  
  virtual DataType GetValueType() = 0;

  virtual EvictStrategy GetEvictStrategy() const = 0;

  virtual const InitializerArgs &GetInitializerArgs() const = 0;

};

class VariableFactory {
public:
  static std::shared_ptr<DynamicVariableBase> Create(
      DataType keyType, DataType valueType, EvictStrategy evictType,
      int64_t dim, size_t initCapacity, size_t maxCapacity,
      size_t maxHbmForVectors, size_t maxBucketSize, float maxLoadFactor,
      int blockSize, int ioBlockSize, int deviceId, bool ioByCpu,
      bool useConstantMemory, int reservedKeyStartBit,
      size_t numOfBucketsPerAlloc, const InitializerArgs &initializerArgs,
      const SafeCheckMode safeCheckMode = SafeCheckMode::IGNORE, 
      const OptimizerType optimizerType = OptimizerType::Null);
};

} // namespace dyn_emb
#endif // DYNAMIC_VARIABLE_BASE_H
