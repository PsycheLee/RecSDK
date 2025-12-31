
#include <iostream>
#include "register_custom_pass.h"
#include "all_ops.h"

using namespace std;
using namespace ge;

namespace {

constexpr const char* kOpNameData = "Data";
constexpr const char* kOpNameConst = "Const";
constexpr const char* kOpNameConstant = "Constant";
constexpr const char* kOpNameMatmulV2 = "MatMulV2";
constexpr const char* kOpNameMatmulV3 = "MatMulV3";
constexpr const int32_t RecursionSearchMaxLevel = 10;

#define CHECK_RET_SUCCESS(op, msg)                                                                  \
    do {                                                                                            \
        auto ret = (op);                                                                            \
        if (ret != GRAPH_SUCCESS) {                                                                 \
            std::cout << "msy_debug---------------------Failed on operation: " << msg << std::endl; \
            return ret;                                                                             \
        } else {                                                                                    \
        }                                                                                           \
    } while (0)

GNode FindLastNode(GNode& node, int32_t index)
{
    std::pair<GNodePtr, int32_t> inputNode = node.GetInDataNodesAndPortIndexs(index);
    ge::GNode& input_node = *inputNode.first;
    return input_node;
}

bool CheckNodeType(GNode& node, const char* node_type)
{
    ge::AscendString type;
    node.GetType(type);
    std::string out_node_type(type.GetString());
    std::string std_string(node_type);
    if (out_node_type == node_type) {
        return true;
    }
    return false;
}

}  // namespace

bool RecursionSearchConcatNode(GNode& src_node, GNode& root_node, int32_t search_level, int32_t& matmul_node_level)
{
    // 递归结束条件
    if (search_level > RecursionSearchMaxLevel) {
        return false;
    } else {
        GNode next_node;
        int32_t no_const_node_num = 0;

        auto node_inputs_size = src_node.GetInputsSize();
        if (node_inputs_size == -1 || node_inputs_size == 0) {
            return false;
        }
        if (CheckNodeType(src_node, kOpNameConst) || CheckNodeType(src_node, kOpNameConstant) ||
            CheckNodeType(src_node, kOpNameData)) {
            return false;
        }
        for (int32_t i = 0; i < node_inputs_size; i++) {
            GNode tmp_node = FindLastNode(src_node, i);
            if (CheckNodeType(tmp_node, kOpNameConst) || CheckNodeType(tmp_node, kOpNameConstant)) {
                continue;
            } else if (no_const_node_num == 0) {
                next_node = tmp_node;
            }
            no_const_node_num++;
        }

        if (no_const_node_num >= 2) {
            root_node = src_node;
            return true;
        }

        if (CheckNodeType(src_node, kOpNameMatmulV2) || CheckNodeType(src_node, kOpNameMatmulV3)) {
            matmul_node_level += 1;
        }

        return RecursionSearchConcatNode(next_node, root_node, search_level + 1, matmul_node_level);
    }
}

void FindSameLevelMatmulNode(GraphPtr& graph, CustomPassContext& custom_context,
                             std::map<std::string, std::map<int32_t, std::vector<GNode>>>& matmul_node_map)
{
    std::vector<GNode> nodes = graph->GetAllNodes();
    for (GNode& node : nodes) {
        if (CheckNodeType(node, kOpNameMatmulV2) || CheckNodeType(node, kOpNameMatmulV3)) {
            int32_t matmul_node_level = 0;
            GNode root_node;
            bool search_concat_flag = RecursionSearchConcatNode(node, root_node, 0, matmul_node_level);
            if (search_concat_flag) {
                ge::AscendString name;
                root_node.GetName(name);
                std::string root_node_name(name.GetString());
                matmul_node_map[root_node_name][matmul_node_level].push_back(node);
            }
        }
    }
}

graphStatus CheckMatmulShape(std::vector<GNode> matmul_node_list, bool& transpose_attr_x1_compare,
                             bool& transpose_attr_x2_compare)
{
    GNode node_matmul = matmul_node_list[0];

    CHECK_RET_SUCCESS(node_matmul.GetAttr("transpose_x1", transpose_attr_x1_compare),
                      "get matmul transpose_x1 compare attr");
    CHECK_RET_SUCCESS(node_matmul.GetAttr("transpose_x2", transpose_attr_x2_compare),
                      "get matmul transpose_x2 compare attr");

    TensorDesc matmul_input_0;

    CHECK_RET_SUCCESS(node_matmul.GetInputDesc(0, matmul_input_0), "get matmul input 0 desc");
    TensorDesc matmul_input_1;
    CHECK_RET_SUCCESS(node_matmul.GetInputDesc(1, matmul_input_1), "get matmul input 1 desc");
    Shape matmul_input_0_shape = matmul_input_0.GetShape();
    std::vector<int64_t> matmul_input_0_dims = matmul_input_0_shape.GetDims();
    Shape matmul_input_1_shape = matmul_input_1.GetShape();
    std::vector<int64_t> matmul_input_1_dims = matmul_input_1_shape.GetDims();
    for (int32_t matmul_index = 1; matmul_index < matmul_node_list.size(); matmul_index++) {
        GNode node_matmul = matmul_node_list[matmul_index];
        bool transpose_attr_x1 = false;
        bool transpose_attr_x2 = false;
        CHECK_RET_SUCCESS(node_matmul.GetAttr("transpose_x1", transpose_attr_x1), "get matmul transpose_x1 attr");
        CHECK_RET_SUCCESS(node_matmul.GetAttr("transpose_x2", transpose_attr_x2), "get matmul transpose_x2 attr");
        if (transpose_attr_x1_compare != transpose_attr_x1 || transpose_attr_x2_compare != transpose_attr_x2) {
            return GRAPH_FAILED;
        }

        TensorDesc input_0;
        CHECK_RET_SUCCESS(node_matmul.GetInputDesc(0, input_0), "get matmul input 0 desc");
        TensorDesc input_1;
        CHECK_RET_SUCCESS(node_matmul.GetInputDesc(1, input_1), "get matmul input 1 desc");
        Shape input_0_shape = input_0.GetShape();
        std::vector<int64_t> input_0_dims = input_0_shape.GetDims();
        Shape input_1_shape = input_1.GetShape();
        std::vector<int64_t> input_1_dims = input_1_shape.GetDims();
        if (matmul_input_0_dims.size() != input_0_dims.size()) {
            std::cout << "matmul_input_0_dims not equal" << std::endl;
            return GRAPH_FAILED;
        }
        if (matmul_input_0_dims[0] != input_0_dims[0] || matmul_input_0_dims[1] != input_0_dims[1]) {
            std::cout << "left input shape does not the same" << std::endl;
            return GRAPH_FAILED;
        }
        if (matmul_input_1_dims[0] != input_1_dims[0] || matmul_input_1_dims[1] != input_1_dims[1]) {
            std::cout << "right input shape does not the same" << std::endl;
            return GRAPH_FAILED;
        }
    }
    return GRAPH_SUCCESS;
}

graphStatus ProcessPackNode(GraphPtr& graph, std::vector<GNode> matmul_node_list, GNode& pack_0_node,
                            GNode& pack_1_node, std::string concat_node_name, int32_t index)
{
    auto pack_0 = op::Pack(concat_node_name + "pack_0_" + std::to_string(index))
                      .create_dynamic_input_x(matmul_node_list.size())
                      .set_attr_N(matmul_node_list.size());
    pack_0_node = graph->AddNodeByOp(pack_0);
    auto pack_1 = op::Pack(concat_node_name + "pack_1_" + std::to_string(index))
                      .create_dynamic_input_x(matmul_node_list.size())
                      .set_attr_N(matmul_node_list.size());
    pack_1_node = graph->AddNodeByOp(pack_1);

    for (int32_t matmul_index = 0; matmul_index < matmul_node_list.size(); matmul_index++) {
        GNode matmulNode = matmul_node_list[matmul_index];

        TensorDesc matmul_input_desc_0;
        TensorDesc matmul_input_desc_1;
        CHECK_RET_SUCCESS(matmulNode.GetInputDesc(0, matmul_input_desc_0), "get matmul input 0 desc");
        CHECK_RET_SUCCESS(matmulNode.GetInputDesc(1, matmul_input_desc_1), "get matmul input 1 desc");

        TensorDesc pack_input_0_desc(matmul_input_desc_0);
        TensorDesc pack_input_1_desc(matmul_input_desc_1);
        pack_0_node.UpdateInputDesc(matmul_index, pack_input_0_desc);
        pack_1_node.UpdateInputDesc(matmul_index, pack_input_1_desc);

        std::pair<GNodePtr, int32_t> matmulInputMap = matmulNode.GetInDataNodesAndPortIndexs(0);
        CHECK_RET_SUCCESS(graph->RemoveEdge(*matmulInputMap.first, matmulInputMap.second, matmulNode, 0),
                          "RemoveEdge matmul 0 and matmul 0 input");
        CHECK_RET_SUCCESS(graph->AddDataEdge(*matmulInputMap.first, matmulInputMap.second, pack_0_node, matmul_index),
                          "AddDataEdge pack and matmul 0 input");

        matmulInputMap = matmulNode.GetInDataNodesAndPortIndexs(1);
        CHECK_RET_SUCCESS(graph->RemoveEdge(*matmulInputMap.first, matmulInputMap.second, matmulNode, 1),
                          "RemoveEdge matmul 1 and matmul 1 input");
        CHECK_RET_SUCCESS(graph->AddDataEdge(*matmulInputMap.first, matmulInputMap.second, pack_1_node, matmul_index),
                          "AddDataEdge pack and matmul 1 input");
    }

    CHECK_RET_SUCCESS(pack_0.InferShapeAndType(), "infer pack_0 op shape and type");
    CHECK_RET_SUCCESS(pack_1.InferShapeAndType(), "infer pack_1 op shape and type");
    return GRAPH_SUCCESS;
}

graphStatus ProcessBatchMatmulNode(GraphPtr& graph, GNode& pack_0_node, GNode& pack_1_node, GNode& batch_matmul_node,
                                   std::string concat_node_name, int32_t index, bool& transpose_attr_x1_compare,
                                   bool& transpose_attr_x2_compare)
{
    auto batch_matmul = op::BatchMatMulV2(concat_node_name + "batch_matmul_" + std::to_string(index));
    batch_matmul_node = graph->AddNodeByOp(batch_matmul);
    batch_matmul_node.SetAttr("adj_x1", transpose_attr_x1_compare);
    batch_matmul_node.SetAttr("adj_x2", transpose_attr_x2_compare);

    TensorDesc pack_ouput_desc_0;
    CHECK_RET_SUCCESS(pack_0_node.GetOutputDesc(0, pack_ouput_desc_0), "get pack_0 output 0 desc");

    TensorDesc batch_matmul_input_0_desc(pack_ouput_desc_0);
    batch_matmul_node.UpdateInputDesc(0, batch_matmul_input_0_desc);
    TensorDesc pack_ouput_desc_1;
    CHECK_RET_SUCCESS(pack_1_node.GetOutputDesc(0, pack_ouput_desc_1), "get pack_1 output 0 desc");

    TensorDesc batch_matmul_input_1_desc(pack_ouput_desc_1);
    batch_matmul_node.UpdateInputDesc(1, batch_matmul_input_1_desc);
    CHECK_RET_SUCCESS(batch_matmul.InferShapeAndType(), "infer batch_matmul op shape and type");

    CHECK_RET_SUCCESS(graph->AddDataEdge(pack_0_node, 0, batch_matmul_node, 0), "AddDataEdge pack_0 and batch_matmul");
    CHECK_RET_SUCCESS(graph->AddDataEdge(pack_1_node, 0, batch_matmul_node, 1), "AddDataEdge pack_1 and batch_matmul");
    return GRAPH_SUCCESS;
}

graphStatus ProcessSplitAndSqueezeNode(GraphPtr& graph, std::vector<GNode> matmul_node_list, GNode& batch_matmul_node,
                                       std::string concat_node_name, int32_t index)
{
    auto split = op::Split(concat_node_name + "split_" + std::to_string(index))
                     .set_attr_num_split(matmul_node_list.size())
                     .create_dynamic_output_y(matmul_node_list.size());
    GNode split_node = graph->AddNodeByOp(split);

    std::string split_const_name = "split_const";
    op::Const split_dim_op(split_const_name.c_str());
    TensorDesc split_dim_desc(ge::Shape({1}), FORMAT_ND, DT_INT32);
    split_dim_desc.SetOriginShape(ge::Shape({1}));
    int32_t split_dims = 0;
    Tensor split_dim_tensor(split_dim_desc, reinterpret_cast<const uint8_t*>(&split_dims), sizeof(int32_t));
    split_dim_op.set_attr_value(split_dim_tensor);
    GNode split_dim_gnode = graph->AddNodeByOp(split_dim_op);
    split.SetInput("split_dim", split_dim_op);
    TensorDesc split_dim_gnode_desc(split_dim_desc);
    CHECK_RET_SUCCESS(split_dim_gnode.UpdateOutputDesc(0, split_dim_gnode_desc), "update split output desc");

    split_node.UpdateInputDesc(0, split_dim_gnode_desc);
    TensorDesc batch_matmul_ouput_desc;
    CHECK_RET_SUCCESS(batch_matmul_node.GetOutputDesc(0, batch_matmul_ouput_desc), "get batch_matmul output desc");

    TensorDesc split_input_1_desc(batch_matmul_ouput_desc);
    split_node.UpdateInputDesc(1, split_input_1_desc);
    CHECK_RET_SUCCESS(split.InferShapeAndType(), "infer split op shape and type");
    split.BreakConnect();

    CHECK_RET_SUCCESS(graph->AddDataEdge(split_dim_gnode, 0, split_node, 0), "AddDataEdge split_const and split");
    CHECK_RET_SUCCESS(graph->AddDataEdge(batch_matmul_node, 0, split_node, 1), "AddDataEdge batch_matmul and split");

    for (int32_t matmul_index = 0; matmul_index < matmul_node_list.size(); matmul_index++) {
        GNode matmulNode = matmul_node_list[matmul_index];
        auto squeeze =
            op::Squeeze(concat_node_name + "squeeze_" + std::to_string(index) + "_" + std::to_string(matmul_index));
        GNode squeeze_node = graph->AddNodeByOp(squeeze);

        TensorDesc split_ouput_desc;
        CHECK_RET_SUCCESS(split_node.GetOutputDesc(matmul_index, split_ouput_desc), "get split output desc");

        TensorDesc squeeze_input_desc(split_ouput_desc);
        squeeze_node.UpdateInputDesc(0, squeeze_input_desc);
        CHECK_RET_SUCCESS(squeeze.InferShapeAndType(), "infer squeeze op shape and type");

        CHECK_RET_SUCCESS(graph->AddDataEdge(split_node, matmul_index, squeeze_node, 0),
                          "AddDataEdge splt and squeeze");

        for (int32_t i = 0; i < matmulNode.GetOutputsSize(); i++) {
            std::vector<std::pair<GNodePtr, int32_t>> outputNodes = matmulNode.GetOutDataNodesAndPortIndexs(i);
            for (int32_t j = 0; j < outputNodes.size(); j++) {
                CHECK_RET_SUCCESS(graph->RemoveEdge(matmulNode, i, *outputNodes[j].first, outputNodes[j].second),
                                  "RemoveEdge matmul and matmul output");

                CHECK_RET_SUCCESS(graph->AddDataEdge(squeeze_node, i, *outputNodes[j].first, outputNodes[j].second),
                                  "AddDataEdge squeeze and matmul output");
            }
        }

        CHECK_RET_SUCCESS(graph->RemoveNode(matmulNode), "RemoveEdge matmul node");
    }
    return GRAPH_SUCCESS;
}

graphStatus ReplaceMatmul(GraphPtr& graph, CustomPassContext& custom_context,
                          std::map<std::string, std::map<int32_t, std::vector<GNode>>>& matmul_node_map,
                          int32_t& affect_count)
{
    for (const auto& concat_pair : matmul_node_map) {
        int32_t index = 0;
        std::string concat_node_name = concat_pair.first;
        for (const auto& matmul_list_pair : concat_pair.second) {
            int32_t matmul_level = matmul_list_pair.first;
            std::vector<GNode> matmul_node_list = matmul_list_pair.second;
            if ((matmul_node_list.size() > 1) && (matmul_level != 1)) {
                graphStatus ret = GRAPH_FAILED;
                bool transpose_attr_x1_compare;
                bool transpose_attr_x2_compare;
                ret = CheckMatmulShape(matmul_node_list, transpose_attr_x1_compare, transpose_attr_x2_compare);
                std::cout << "root node is: " << concat_node_name << ";matmul level is: " << matmul_level
                          << ";matmul count it:" << matmul_node_list.size() << std::endl;
                if (ret != GRAPH_SUCCESS) {
                    continue;
                }

                GNode pack_0_node;
                GNode pack_1_node;
                GNode batch_matmul_node;
                ret = ProcessPackNode(graph, matmul_node_list, pack_0_node, pack_1_node, concat_node_name, index);
                if (ret != GRAPH_SUCCESS) {
                    return GRAPH_FAILED;
                }

                ret = ProcessBatchMatmulNode(graph, pack_0_node, pack_1_node, batch_matmul_node, concat_node_name,
                                             index, transpose_attr_x1_compare, transpose_attr_x2_compare);
                if (ret != GRAPH_SUCCESS) {
                    return GRAPH_FAILED;
                }

                ret = ProcessSplitAndSqueezeNode(graph, matmul_node_list, batch_matmul_node, concat_node_name, index);
                if (ret != GRAPH_SUCCESS) {
                    return GRAPH_FAILED;
                }

                index++;
            }
        }
        affect_count++;
    }
    return GRAPH_SUCCESS;
}

graphStatus FusePackBatchMatmulSplitPass(GraphPtr& graph, CustomPassContext& custom_context)
{
    std::cout << "start on fuse pack batch matmul split pass" << std::endl;
    std::map<std::string, std::map<int32_t, std::vector<GNode>>> matmul_node_map;
    FindSameLevelMatmulNode(graph, custom_context, matmul_node_map);
    int32_t affect_count;
    auto ret = ReplaceMatmul(graph, custom_context, matmul_node_map, affect_count);
    std::cout << "fuse pack batch matmul split pass affect count is: " << affect_count << std::endl;
    return ret;
}

REGISTER_CUSTOM_PASS("FusePackBatchMatmulSplitPass")
    .CustomPassFn(FusePackBatchMatmulSplitPass)
    .Stage(CustomPassStage::kAfterInferShape);
