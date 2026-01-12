#### 1.功能描述：
开发者可以通过JSON格式的ranktable文件配置参与集合通信的NPU资源信息，ranktable文件中各类id解释一览：
| ID种类| 定义 |
| --- | --- |
| rank_id | 一次任务中NPU的唯一编号 |
| device_id | 由HDK驱动按NPU物理位置编号，和物理机中的/dev/davinci{X} 对应，容器对其无影响 |
| local_id | 描述NPU在框/服务器内的位置信息，用于物理拓扑表 |
| logic_id | NPU在OS内的逻辑ID |

device_id在os启动后不会变化， 而logic_id按namespace范围从0-n编码。若发生掉卡，logic_id仍会始终保持连续

#### 2.使用方法：
ranktable_samples中提供的ranktable文件仅适配单机单卡场景，可以通过设置对应NPU在物理机上的device_id和local_id进行绑卡
