# rag_pipeline/server/routes/report.py
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, EmailStr
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from typing import Optional
from datetime import datetime

router = APIRouter(prefix="/report", tags=["Report"])

class ReportRequest(BaseModel):
    session_id: str  # Required for conversation history
    email: EmailStr   # Required for sending report

@router.post("/")
def send_conversation_report(req: ReportRequest):
    """
    Compile conversation history and send it to the specified email.
    """
    try:
        # Get conversation history from the session
        from rag_pipeline.conversational.session_manager import session_manager, Session

        # Validate that session_id is provided
        if not req.session_id:
            raise HTTPException(status_code=400, detail="session_id is required to compile conversation history")

        conversation_history = []
        session = session_manager.get_session(req.session_id)
        if not session or not session_manager.sessions.get(req.session_id):
            raise HTTPException(status_code=404, detail=f"Session {req.session_id} not found")

        existing_session = session_manager.sessions[req.session_id]
        # Get all messages for the report
        for msg in existing_session.conversation_state.agent_state.messages:
            conversation_history.append({
                "role": msg.role,
                "content": msg.content,
                "timestamp": getattr(msg, 'timestamp', None)
            })

        # Compile the conversation history into a report format
        report_content = f"Conversation Report\n"
        report_content += f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        report_content += f"Session ID: {req.session_id}\n"
        report_content += f"Compiled from session conversation history\n\n"
        report_content += "Conversation History:\n"
        report_content += "=" * 50 + "\n"

        for i, msg in enumerate(conversation_history):
            role = msg["role"].upper()
            content = msg["content"]
            timestamp = msg.get("timestamp", "")
            report_content += f"{i+1}. [{role}] {content}\n"
            if timestamp:
                report_content += f"   Timestamp: {timestamp}\n"
            report_content += "\n"

        # Add a summary section if there's conversation history
        if conversation_history:
            report_content += "\n" + "=" * 50 + "\n"
            report_content += "SUMMARY OF DISCUSSION:\n"
            report_content += f"- Total interactions: {len(conversation_history)}\n"
            user_msg_count = len([msg for msg in conversation_history if msg['role'] == 'user'])
            assistant_msg_count = len([msg for msg in conversation_history if msg['role'] == 'assistant'])
            report_content += f"- User queries: {user_msg_count}\n"
            report_content += f"- Assistant responses: {assistant_msg_count}\n"
            report_content += f"- Session ID: {req.session_id}\n"

        # Create PDF with conversation history
        pdf_content = create_conversation_pdf(conversation_history)

        # Send the compiled conversation report via email with PDF attachment
        email_result = send_email_with_pdf_attachment(
            req.email,
            f"Conversation Report: Session {req.session_id}",
            f"Please find the attached PDF with the conversation history for session {req.session_id}.",
            pdf_content
        )

        if not email_result["success"]:
            return {
                "topic": f"Session {req.session_id}",
                "summary": f"Report compilation completed ({len(conversation_history)} interactions) but email failed",
                "email_sent": False,
                "message": f"Report compiled but email failed: {email_result['message']}",
                "context_used": conversation_history
            }

        return {
            "topic": f"Session {req.session_id}",
            "summary": f"Conversation report compiled successfully with {len(conversation_history)} interactions",
            "email_sent": True,
            "message": f"Conversation report for session '{req.session_id}' with {len(conversation_history)} interactions sent to {req.email} as PDF attachment",
            "context_used": conversation_history
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def send_email_with_pdf_attachment(to_email: str, subject: str, content: str, pdf_content: bytes = None) -> dict:
    """
    Send an email with the conversation history as a PDF attachment.
    """
    import os
    from email.mime.text import MIMEText
    from email.mime.multipart import MIMEMultipart
    from email.mime.base import MIMEBase
    from email import encoders

    # Get email configuration from environment
    smtp_server = os.getenv("SMTP_SERVER", "smtp.gmail.com")
    smtp_port = int(os.getenv("SMTP_PORT", "587"))
    sender_email = os.getenv("EMAIL_ADDRESS")
    sender_password = os.getenv("EMAIL_PASSWORD")

    if not sender_email or not sender_password:
        return {
            "success": False,
            "message": "Email configuration not set. Please set EMAIL_ADDRESS and EMAIL_PASSWORD environment variables."
        }

    try:
        # Create message
        msg = MIMEMultipart()
        msg['From'] = sender_email
        msg['To'] = to_email
        msg['Subject'] = subject

        # Add plain text content
        msg.attach(MIMEText(content, 'plain'))

        # If PDF content is provided, attach it
        if pdf_content:
            # Create PDF attachment
            pdf_part = MIMEBase('application', 'octet-stream')
            pdf_part.set_payload(pdf_content)
            encoders.encode_base64(pdf_part)
            pdf_part.add_header(
                'Content-Disposition',
                f'attachment; filename=conversation_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pdf'
            )
            msg.attach(pdf_part)

        # Create SMTP session
        server = smtplib.SMTP(smtp_server, smtp_port)
        server.starttls()  # Enable security
        server.login(sender_email, sender_password)

        # Send email
        text = msg.as_string()
        server.sendmail(sender_email, to_email, text)
        server.quit()

        return {"success": True, "message": "Email sent successfully"}

    except Exception as e:
        return {"success": False, "message": str(e)}


def create_conversation_pdf(conversation_history: list) -> bytes:
    """
    Create a PDF document with the conversation history.
    """
    from io import BytesIO
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.lib import colors

    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()

    # Custom styles
    user_style = ParagraphStyle(
        'UserStyle',
        parent=styles['Normal'],
        textColor=colors.blue,
        fontSize=12,
        spaceAfter=12,
        leftIndent=20,
        rightIndent=20
    )

    assistant_style = ParagraphStyle(
        'AssistantStyle',
        parent=styles['Normal'],
        textColor=colors.black,
        fontSize=12,
        spaceAfter=12,
        leftIndent=20,
        rightIndent=20
    )

    header_style = ParagraphStyle(
        'HeaderStyle',
        parent=styles['Heading1'],
        fontSize=16,
        alignment=1  # Center alignment
    )

    # Create story
    story = []

    # Title
    story.append(Paragraph("Medical RAG Conversation Report", header_style))
    story.append(Spacer(1, 0.2*inch))

    # Session information
    story.append(Paragraph(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
    story.append(Spacer(1, 0.1*inch))
    story.append(Paragraph("Conversation History:", styles['Heading2']))
    story.append(Spacer(1, 0.2*inch))

    # Add each message to the PDF
    for i, msg in enumerate(conversation_history):
        role = msg["role"].upper()
        content = msg["content"]
        timestamp = msg.get("timestamp", "")

        if role == "USER":
            story.append(Paragraph(f"<b>User:</b> {content}", user_style))
        elif role == "ASSISTANT":
            story.append(Paragraph(f"<b>Assistant:</b> {content}", assistant_style))
        else:
            story.append(Paragraph(f"<b>{role}:</b> {content}", styles['Normal']))

        if timestamp:
            story.append(Paragraph(f"<i>Timestamp: {timestamp}</i>", styles['Italic']))
        story.append(Spacer(1, 0.1*inch))

    # Add summary if there are messages
    if conversation_history:
        story.append(PageBreak())
        story.append(Paragraph("Summary", styles['Heading1']))
        user_msg_count = len([msg for msg in conversation_history if msg['role'] == 'user'])
        assistant_msg_count = len([msg for msg in conversation_history if msg['role'] == 'assistant'])

        story.append(Paragraph(f"Total interactions: {len(conversation_history)}", styles['Normal']))
        story.append(Paragraph(f"User queries: {user_msg_count}", styles['Normal']))
        story.append(Paragraph(f"Assistant responses: {assistant_msg_count}", styles['Normal']))

    # Build PDF
    doc.build(story)
    pdf_content = buffer.getvalue()
    buffer.close()

    return pdf_content