import markdown
from docx import Document
from docx.shared import Pt
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
import sys
import os

def convert_md_to_docx(md_file_path, docx_file_path):
    """将Markdown文件转换为Word文档"""
    # 读取Markdown文件
    with open(md_file_path, 'r', encoding='utf-8') as f:
        md_content = f.read()
    
    # 转换Markdown为HTML
    html = markdown.markdown(md_content, extensions=['tables', 'fenced_code'])
    
    # 创建Word文档
    doc = Document()
    
    # 设置默认字体为宋体
    style = doc.styles['Normal']
    font = style.font
    font.name = '宋体'
    font.size = Pt(10.5)  # 五号字体
    style._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
    
    # 添加标题
    lines = md_content.split('\n')
    in_code_block = False
    in_list = False
    
    for line in lines:
        if line.startswith('# '):
            # 一级标题
            paragraph = doc.add_heading(level=1)
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = paragraph.add_run(line[2:])
            run.font.size = Pt(14)
        elif line.startswith('## '):
            # 二级标题
            paragraph = doc.add_heading(level=2)
            run = paragraph.add_run(line[3:])
            run.font.size = Pt(12)
        elif line.startswith('### '):
            # 三级标题
            paragraph = doc.add_heading(level=3)
            run = paragraph.add_run(line[4:])
            run.font.size = Pt(10.5)
        elif line.startswith('#### '):
            # 四级标题
            paragraph = doc.add_heading(level=4)
            run = paragraph.add_run(line[5:])
            run.font.size = Pt(10.5)
        elif line.startswith('```') or line.startswith('`'):
            # 代码块处理
            if line.startswith('```'):
                in_code_block = not in_code_block
                if in_code_block:
                    # 开始代码块
                    paragraph = doc.add_paragraph()
                    paragraph.style = 'Normal'
                    run = paragraph.add_run(line[3:] if len(line) > 3 else '')
                    run.font.name = 'Courier New'
                else:
                    # 结束代码块
                    pass
            else:
                # 行内代码
                paragraph = doc.add_paragraph()
                run = paragraph.add_run(line)
                run.font.name = 'Courier New'
        elif line.startswith('- ') or line.startswith('* ') or line.startswith('+ '):
            # 无序列表
            paragraph = doc.add_paragraph(style='List Bullet')
            run = paragraph.add_run(line[2:])
        elif line.startswith('1. ') or line.startswith('2. ') or line.startswith('3. ') or line.startswith('4. ') or line.startswith('5. ') or line.startswith('6. ') or line.startswith('7. ') or line.startswith('8. ') or line.startswith('9. '):
            # 有序列表
            paragraph = doc.add_paragraph(style='List Number')
            run = paragraph.add_run(line[3:])
        elif line.strip() == '':
            # 空行
            doc.add_paragraph()
        else:
            # 普通段落
            paragraph = doc.add_paragraph()
            run = paragraph.add_run(line)
            # 设置字体
            run.font.name = '宋体'
            run._element.rPr.rFonts.set(qn('w:eastAsia'), '宋体')
            run.font.size = Pt(10.5)  # 五号字体
    
    # 保存Word文档
    doc.save(docx_file_path)
    print(f"已成功将 {md_file_path} 转换为 {docx_file_path}")

if __name__ == "__main__":
    # 转换第一个文件
    md_file1 = "dense_embedding_codegen_lookup_function_design.md"
    docx_file1 = "dense_embedding_codegen_lookup_function_design.docx"
    convert_md_to_docx(md_file1, docx_file1)
    
    # 转换第二个文件
    md_file2 = "dense_embedding_codegen_lookup_function_grad_design.md"
    docx_file2 = "dense_embedding_codegen_lookup_function_grad_design.docx"
    convert_md_to_docx(md_file2, docx_file2)
    
    print("所有文件转换完成！")