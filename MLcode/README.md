# MLcode

โครงสร้างโปรเจกต์สำหรับงาน Machine Learning (ML) และแบบฝึกหัด

## โครงสร้างไฟล์

- `data/` : สำหรับเก็บชุดข้อมูล (datasets)
- `notebooks/` : สำหรับ Jupyter Notebooks หรือไฟล์ทดลองต่าง ๆ
- `src/` : สำหรับเก็บ source code หลัก (เช่น preprocessing, model, utils)
- `outputs/` : สำหรับผลลัพธ์ เช่น รูปภาพ กราฟ โมเดลที่เทรนแล้ว
- `requirements.txt` : รายการไลบรารีที่ต้องติดตั้ง
- `.venv/` : virtual environment สำหรับโปรเจกต์นี้

## วิธีเริ่มต้นใช้งาน

1. สร้าง virtual environment ด้วย Python ที่ติดตั้งผ่าน Homebrew:

   ```sh
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. เพิ่มไลบรารีที่ต้องการใน `requirements.txt` แล้วติดตั้งใหม่ด้วย `pip install -r requirements.txt`

---