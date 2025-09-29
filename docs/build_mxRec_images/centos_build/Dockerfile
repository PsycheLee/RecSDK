# please configure 根据实际情况使用基础镜像
FROM ascendhub.huawei.com/public-ascendhub/centos:7.6.1810

WORKDIR /tmp

COPY ./gcc-7.3.0.tar.gz ./
COPY ./cmake-3.20.6.tar.gz ./
COPY ./ucx-master.zip ./
COPY ./openmpi-4.1.5.tar.gz ./
COPY ./Python-3.7.5.tar.xz ./
COPY ./hdf5-1.10.5.tar.gz ./

COPY ./version.info ./
COPY ./ascend_install.info ./
COPY ./Ascend-cann-toolkit_*.run ./
COPY ./Ascend-cann-kernels-*.run ./
COPY ./npu_bridge-1.15.0-*.whl ./
COPY ./npu_device-2.6.5-*.whl ./
COPY ./Ascend-recsdk-npu-ops*.tar.gz ./

# 根据实际情况选择安装需要的依赖，如果一些依赖不需要可以将对应代码去掉或注释；同时，确保下载的依赖的包名与如下代码中的包名一致，
# 否则在安装对应的依赖时可能出现找不到文件的错误。
# wget -O /etc/yum.repos.d/CentOS-Base.repo https://mirrors.huaweicloud.com/repository/conf/CentOS-7-anon.repo --no-check-certificate
# 1.安装编译环境
RUN mv /etc/yum.repos.d/CentOS-Base.repo /etc/yum.repos.d/CentOS-Base.repo.bak && \
    cp -f ./CentOS-Base.repo /etc/yum.repos.d/ && \
    yum makecache && \
    yum -y install net-tools make wget unzip zlib-devel bzip2 bzip2-devel openssl-devel ncurses-devel openssh-clients \
    openssh-server sqlite-devel openmpi-devel readline-devel tk-devel gdbm-devel db4-devel libpcap-devel xz-devel \
    libffi-devel hdf5-devel patch pciutils lcov vim dos2unix gcc-c++ automake autoconf m4 perl git e2fsprogs sudo libtool && \
    yum clean all && \
    rm -rf /var/cache/yum
# 注：openssh-server为双机训练样例需要，仅单机训练时可去掉

# wget https://mirrors.huaweicloud.com/gnu/gcc/gcc-7.3.0/gcc-7.3.0.tar.gz --no-check-certificate
# 2.安装gcc-7.3.0
RUN source /etc/profile && \
    tar -zxvf gcc-7.3.0.tar.gz && \
    cd gcc-7.3.0 && \
    wget https://mirrors.huaweicloud.com/gnu/gmp/gmp-6.1.0.tar.bz2 --no-check-certificate && \
    wget https://mirrors.huaweicloud.com/gnu/mpfr/mpfr-3.1.4.tar.bz2 --no-check-certificate && \
    wget https://mirrors.huaweicloud.com/gnu/mpc/mpc-1.0.3.tar.gz --no-check-certificate && \
    wget https://mindx.obs.cn-south-1.myhuaweicloud.com/opensource/isl-0.16.1.tar.bz2 --no-check-certificate && \
    sed -i "246s/tar -xf "${ar}"/tar --no-same-owner -xf "${ar}"/" contrib/download_prerequisites && \
    ./contrib/download_prerequisites && \
    ./configure --enable-languages=c,c++ --disable-multilib --with-system-zlib --prefix=/usr/local/gcc7.3.0 && \
    make -j && make -j install && cd .. && \
    find gcc-7.3.0/ -name libstdc++.so.6.0.24 -exec cp {} /lib64/ \; && \
    rm -rf gcc-7.3.0*

ENV LD_LIBRARY_PATH=/usr/local/gcc7.3.0/lib64:$LD_LIBRARY_PATH \
    PATH=/usr/local/gcc7.3.0/bin:$PATH

RUN mv /usr/bin/cc /usr/bin/cc.bak && \
    mv /usr/bin/c++ /usr/bin/c++.bak && \
    ln -sf /usr/local/gcc7.3.0/bin/gcc /usr/bin/cc && \
    ln -sf /usr/local/gcc7.3.0/bin/g++ /usr/bin/c++

# wget https://cmake.org/files/v3.20/cmake-3.20.6.tar.gz --no-check-certificate
# 3.安装cmake
RUN source /etc/profile && gcc -v && tar -zxf cmake-3.20.6.tar.gz && \
    cd cmake-3.20.6 && \
    ./bootstrap && make && make install && cd .. && \
    rm -rf cmake-3.20.6*

# 4.安装ucx
RUN source /etc/profile && gcc -v && unzip ucx-master.zip && \
    cd ucx-master && \
    ./autogen.sh && \
    ./contrib/configure-release --prefix=/usr/local/ucx && \
    make && make install && cd .. && \
    rm -rf ucx-master*

# 5.安装openmpi，需要配置ucx
RUN source /etc/profile && gcc -v && tar -zxvf openmpi-4.1.5.tar.gz && \
    cd openmpi-4.1.5 && \
    ./configure --prefix=/usr/local/openmpi CFLAGS="-fPIC" CXXFLAGS="-fPIC" --enable-orterun-prefix-by-default --enable-mpi-cxx --disable-mpi-fortran --with-ucx=/usr/local/ucx && \
    make -j 16 && make install && cd .. && \
    rm -rf openmpi-4.1.5*
# 将openmpi的库路径永久加入系统动态链接器缓存
RUN echo "/usr/local/openmpi/lib" > /etc/ld.so.conf.d/openmpi.conf && ldconfig

ENV LD_LIBRARY_PATH=/usr/local/openmpi/lib:$LD_LIBRARY_PATH \
    PATH=/usr/local/openmpi/bin:$PATH
# 验证
RUN which mpirun && mpirun --version &&ldconfig -p | grep libmpi

# find /etc/ -name openssl.cnf -printf "%h\n"
# wget https://www.openssl.org/source/openssl-1.1.1w.tar.gz --no-check-certificate
# 6.安装openssl-1.1.1w
RUN source /etc/profile && \
    gcc -v && tar -zxvf openssl-1.1.1w.tar.gz && cd openssl-1.1.1w && \
    ./config --prefix=/usr/local/openssl_1.1.1 --libdir=lib --openssldir=/etc/pki/tls shared zlib && \
    make -j 32 && make install && cd .. && \
    rm -rf openssl-1.1.1w*

RUN echo "/usr/local/openssl_1.1.1/lib" > /etc/ld.so.conf.d/openssl-1.1.1.conf && ldconfig
ENV PATH=/usr/local/openssl_1.1.1/bin:$PATH \
    LD_LIBRARY_PATH=/usr/local/openssl_1.1.1/lib:$LD_LIBRARY_PATH

#export PATH=/usr/local/openssl_1.1.1/bin:$PATH \
#export LD_LIBRARY_PATH=/usr/local/openssl_1.1.1/lib:$LD_LIBRARY_PATH

# 验证
RUN openssl version -a && ldd $(which openssl) | grep ssl


# wget https://mirrors.huaweicloud.com/python/3.7.5/Python-3.7.5.tar.xz --no-check-certificate
# 7.安装python3.7.5
RUN source /etc/profile && gcc -v && tar -xvf Python-3.7.5.tar.xz && \
    cd Python-3.7.5 && \
    mkdir -p build && cd build && \
    ../configure --prefix=/usr/local/python3.7.5 \
    --config-cache \
    --disable-option-checking \
    --enable-optimizations=yes \
    --enable-shared  \
    --with-openssl=/usr/local/openssl_1.1.1  \
    --with-openssl-rpath=auto && \
    make -j && make install && \
    cd ../../ && rm -rf Python-3.7.5* && \
    ldconfig

ENV PATH=$PATH:/usr/local/python3.7.5/bin \
    LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/python3.7.5/lib

# 验证
RUN python3 -VV && python3 -c "import ssl, sys; print(ssl.OPENSSL_VERSION)"

# 配置python源
RUN mkdir ~/.pip && touch ~/.pip/pip.conf && \
    echo "[global]" > ~/.pip/pip.conf && \
    echo "trusted-host=mirrors.aliyun.com" >> ~/.pip/pip.conf && \
    echo "index-url=https://mirrors.aliyun.com/pypi/simple/" >> ~/.pip/pip.conf && \
    echo "timeout=200" >> ~/.pip/pip.conf


# 8.安装hdf5
RUN source /etc/profile && gcc -v && tar -zxvf hdf5-1.10.5.tar.gz && \
    cd hdf5-1.10.5 && \
    ./configure --prefix=/usr/local/hdf5 --enable-shared --enable-hl && \
    make && make install && cd .. && rm -rf hdf5-1.10.5*

RUN echo "/usr/local/hdf5/lib" > /etc/ld.so.conf.d/hdf5.conf && ldconfig
ENV HDF5_DIR=/usr/local/hdf5 \
    PATH=/usr/local/hdf5/bin:$PATH

# 验证
RUN ldconfig -p | grep hdf5


# 9.安装python包
# 安装mpi4py时使用该环境变量，安装完成后取消
# 系统库：/usr/lib64/openmpi/bin/mpicc
ENV CC=/usr/local/openmpi/bin/mpicc
ENV CC=/usr/local/openmpi/bin/mpicc

#export CC=/usr/local/openmpi/bin/mpicc
#export CXX=/usr/local/openmpi/bin/mpicxx

RUN pip3.7 install -U pip && \
    pip3.7 install numpy && \
    pip3.7 install decorator && \
    pip3.7 install sympy==1.4 && \
    pip3.7 install cffi==1.12.3 && \
    pip3.7 install pyyaml && \
    pip3.7 install pathlib2 && \
    pip3.7 install pandas && \
    pip3.7 install grpcio && \
    pip3.7 install grpcio-tools && \
    pip3.7 install protobuf==3.20.0 && \
    pip3.7 install scipy && \
    pip3.7 install requests && \
    pip3.7 install mpi4py && \
    pip3.7 install scikit-learn && \
    pip3.7 install easydict && \
    pip3.7 install attrs && \
    pip3.7 install pytest==7.1.1 && \
    pip3.7 install pytest-cov==4.1.0 && \
    pip3.7 install pytest-html && \
    pip3.7 install Cython && \
    pip3.7 install h5py==3.1.0 && \
    pip3.7 install funcsigs && \
    pip3.7 install tqdm && \
    pip3.7 install portalocker && \
    rm -rf /root/.cache/pip

RUN unset CC

# 9.设置驱动路径环境变量
ARG ASCEND_BASE=/usr/local/Ascend
ENV LD_LIBRARY_PATH=$ASCEND_BASE/driver/lib64:$ASCEND_BASE/driver/lib64/common:$ASCEND_BASE/driver/lib64/driver:$LD_LIBRARY_PATH

# 10.CANN相关参数
ARG TOOLKIT_PKG=Ascend-cann-toolkit*.run
ARG KERNEL_PKG=Ascend-cann-kernels*.run

# 11.安装ascend-toolkit和kernels算子包
RUN umask 0027 && \
    mkdir -p $ASCEND_BASE/driver && \
    /usr/bin/cp -f version.info $ASCEND_BASE/driver/ && \
    /usr/bin/cp -f ascend_install.info /etc/ && \
    chmod +x $TOOLKIT_PKG && \
    bash $TOOLKIT_PKG --quiet --install --install-path=$ASCEND_BASE && \
    chmod +x $KERNEL_PKG && \
    bash $KERNEL_PKG --quiet --install && \
    source $ASCEND_BASE/ascend-toolkit/set_env.sh && \
    rm -rf /root/.cache/pip && \
    rm -f $TOOLKIT_PKG && \
    rm -f $KERNEL_PKG && \
    rm -rf $ASCEND_BASE/driver && \
    rm -rf /etc/ascend_install.info

# 12.安装tf相关的Python包以及Rec SDK
# 默认构建tf1的镜像，构建tf2镜像自行修改参数
ARG TF_VER=1.15.0
ARG TF1_PLUGIN=npu_bridge-1.15.0-*.whl
ARG TF2_PLUGIN=npu_device-2.6.5-*.whl

RUN pip3.7 install tensorflow==${TF_VER} && \
    pip3.7 install tf_slim && \
    HOROVOD_WITH_MPI=1 HOROVOD_WITH_TENSORFLOW=1 pip3.7 install horovod --no-cache-dir && \
    pip3.7 install $TF1_PLUGIN --force-reinstall && \
    pip3.7 install $TF2_PLUGIN --force-reinstall && \
    tar -zxvf Ascend-recsdk-npu-ops*.tar.gz && \
    pip3.7 install mindxsdk-mxrec/{tf1|tf2}_whl/mx_rec-*.whl --force-reinstall && \
    rm -rf /root/.cache/pip

# 13.清理临时目录
RUN rm -rf ./*