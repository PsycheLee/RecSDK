git clone https://github.com/anuragajay/decision-diffuser.git
cd ..
git apply ../dd.patch
cd code/analysis
echo "patch包已打入，修改npu_env.sh文件和launch.sh文件运行ddm模型“