import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "青鳉胚胎时序质量评估工作台",
  description:
    "基于 RISC-V 边缘显微镜的青鳉胚胎多模态时序质量评估与 CanMV K230 推理验证工作台。",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="zh-CN">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}
