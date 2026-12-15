"""
Creates a sample multi-page PDF (an employee handbook) to practise with.
Run once:  python stage5/make_sample_pdf.py
Then you can also drop YOUR OWN PDFs into stage5/pdfs/.
"""
from pathlib import Path

from fpdf import FPDF

OUT = Path(__file__).parent / "pdfs" / "acme_employee_handbook.pdf"

PAGES = {
    "1. Welcome and Working Hours": [
        "Welcome to ACME Corp. This handbook explains the rules and benefits that apply to all employees in India.",
        "Standard working hours are 9:30 AM to 6:30 PM, Monday to Friday, with a one-hour lunch break. "
        "Core hours, when every employee must be available, are 11 AM to 4 PM.",
        "Employees in the support team work in shifts. Night shift employees receive a shift allowance of 300 INR per night.",
    ],
    "2. Leave Policy": [
        "Full-time employees receive 24 paid leave days per calendar year. Part-time employees receive leave in proportion to their working hours.",
        "Up to 10 unused leave days may be carried forward to the next calendar year. Any additional unused days lapse on 31 December.",
        "Leave longer than 5 consecutive working days needs manager approval at least 2 weeks in advance.",
        "Mothers receive 26 weeks of paid maternity leave. Fathers receive 2 weeks of paid paternity leave, "
        "to be taken within 3 months of the child's birth.",
        "Employees also get 12 sick leave days per year. A doctor's certificate is required for more than 2 consecutive sick days.",
    ],
    "3. Work From Home": [
        "Employees can work from home up to 2 days per week with their manager's approval.",
        "New joiners must work from the office for their first 3 months.",
        "When working from home, employees must be reachable on chat and phone during core hours and must use the company VPN.",
        "A one-time home office allowance of 10000 INR is paid to help buy a chair, desk or monitor.",
    ],
    "4. Salary and Benefits": [
        "Salaries are credited on the last working day of every month. Payslips are available on the HR portal.",
        "Annual salary reviews happen every April and are based on the yearly performance rating.",
        "Health insurance covers the employee, spouse and up to two children, with a cover of 5 lakh INR per year.",
        "Employees get a free gym membership at partner gyms and a yearly learning budget of 25000 INR for courses and books.",
    ],
    "5. IT and Security": [
        "Every employee receives a company laptop on joining. Laptops are replaced every 3 years. Personal laptops must not be used for company work.",
        "Passwords must be at least 12 characters long and changed every 90 days. Multi-factor authentication is mandatory for email and VPN.",
        "A lost or stolen laptop or phone must be reported to the IT helpdesk within 24 hours so it can be remotely locked.",
    ],
    "6. Travel and Expenses": [
        "All business travel must be booked through the company travel portal at least 7 days in advance, unless it is an emergency.",
        "Economy class is used for flights under 6 hours. Business class is allowed for flights over 6 hours for managers and above.",
        "Hotel stays are reimbursed up to 5000 INR per night in metro cities (Mumbai, Delhi, Bengaluru, Chennai) and up to 3500 INR per night elsewhere.",
        "Employees receive a daily food allowance of 1200 INR while travelling. Expenses must be claimed within 30 days with original receipts.",
    ],
    "7. Leaving the Company": [
        "The notice period is 60 days for all employees, or 30 days during the probation period.",
        "Laptops and ID cards must be returned to the IT department on the last working day.",
        "Unused leave days, up to a maximum of 30, are paid out in the final settlement, which is processed within 45 days.",
    ],
}


def main():
    OUT.parent.mkdir(exist_ok=True)
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=20)
    for title, paragraphs in PAGES.items():          # one section per page
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.multi_cell(0, 10, f"ACME Corp Employee Handbook 2026 - {title}")
        pdf.ln(4)
        pdf.set_font("Helvetica", size=12)
        for p in paragraphs:
            pdf.multi_cell(0, 7, p)
            pdf.ln(3)
    pdf.output(str(OUT))
    print(f"Created {OUT} ({len(PAGES)} pages)")


if __name__ == "__main__":
    main()
